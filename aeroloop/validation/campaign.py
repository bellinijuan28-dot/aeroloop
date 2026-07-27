"""Phase-0 validation campaign.

Collects the Ahmed-body and DrivAerML validation cases, scores them against
reference data, records everything in the provenance database, and returns a
PASS/FAIL verdict. The verdict is what :func:`aeroloop.provenance.gate.
require_passing_gate` later enforces.

A case can end in one of four states, and they are deliberately distinct:

``SCORED``      ran, converged, and was compared against a citable reference.
``NOT_RUN``     the CFD was never executed (no result to score).
``UNCONVERGED`` ran but failed the convergence criteria; it gets no Cd.
``NO_REFERENCE`` ran and converged, but no citable reference value exists.

Only ``SCORED`` cases can contribute a pass. The other three block the gate,
because a gate that passes on missing evidence is worse than no gate.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Sequence

from aeroloop.cfd import forces
from aeroloop.cfd.case import CaseSpec, background_grid
from aeroloop.cfd.runner import parse_check_mesh, read_boundary_patches
from aeroloop.errors import ReferenceDataError
from aeroloop.geom.ahmed import AhmedGeometry
from aeroloop.logging_setup import get_logger
from aeroloop.provenance.db import ProvenanceDB
from aeroloop.provenance.gate import code_version, config_hash
from aeroloop.validation import references
from aeroloop.validation.ahmed_case import (
    DEFAULT_LEVELS,
    AhmedMeshLevel,
    blockage_ratio,
    build_spec,
)
from aeroloop.validation.drivaerml import (
    DATASET_CITATION,
    REFERENCE_METHOD_NOTE,
    DrivAerMLRun,
)
from aeroloop.validation.gci import Grid, GciResult, grid_convergence

log = get_logger(__name__)


class CaseState(str, Enum):
    SCORED = "SCORED"
    NOT_RUN = "NOT_RUN"
    UNCONVERGED = "UNCONVERGED"
    NO_REFERENCE = "NO_REFERENCE"


@dataclass(frozen=True)
class GateCriteria:
    """Acceptance thresholds for the Phase-0 gate."""

    max_cd_error_percent: float = 5.0
    yplus_band: tuple[float, float] = (30.0, 300.0)
    required_ahmed_angles: tuple[float, ...] = (25.0, 35.0)
    required_drivaerml_runs: int = 5
    #: Require the finest grid's GCI to be below this, in percent.
    max_gci_percent: float = 3.0


@dataclass
class CaseOutcome:
    """Result of one validation case."""

    name: str
    family: str
    state: CaseState
    slant_angle_deg: float | None = None
    level: str | None = None
    n_cells: int | None = None
    cd: float | None = None
    cl: float | None = None
    converged: bool = False
    convergence_reason: str = ""
    reference_value: float | None = None
    reference_source: str | None = None
    reference_status: str | None = None
    error_percent: float | None = None
    within_tolerance: bool | None = None
    yplus_min: float | None = None
    yplus_max: float | None = None
    yplus_mean: float | None = None
    max_non_ortho: float | None = None
    max_skewness: float | None = None
    blockage_ratio: float | None = None
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        data = {k: v for k, v in self.__dict__.items()}
        data["state"] = self.state.value
        return data


@dataclass
class GateOutcome:
    """Overall Phase-0 verdict."""

    status: str
    criteria: GateCriteria
    ahmed: list[CaseOutcome]
    drivaerml: list[CaseOutcome]
    gci: dict[str, GciResult]
    blocking_reasons: list[str]
    caveats: list[str]
    code_version: str
    solver_version: str
    config_hash: str

    @property
    def passed(self) -> bool:
        return self.status == "PASS"


def _load_case_outcome(
    case_dir: Path,
    spec: CaseSpec,
    geom: AhmedGeometry,
    level_name: str,
    reference: references.ExperimentalReference,
    criteria: GateCriteria,
) -> CaseOutcome:
    """Score one Ahmed case from its run directory."""
    name = spec.name
    outcome = CaseOutcome(
        name=name,
        family="ahmed",
        state=CaseState.NOT_RUN,
        slant_angle_deg=geom.slant_angle_deg,
        level=level_name,
        blockage_ratio=blockage_ratio(spec, geom),
        reference_status=reference.status.value,
        reference_source=reference.source,
        reference_value=reference.value,
    )

    coeff_file = case_dir / "postProcessing" / "forceCoeffs"
    if not coeff_file.is_dir():
        outcome.notes.append(f"no forceCoeffs output under {case_dir}")
        return outcome

    result = forces.assess(case_dir, symmetry_factor=spec.forces.symmetry_factor)
    outcome.converged = result.converged
    outcome.convergence_reason = result.reason

    yplus = [y for y in forces.read_yplus(case_dir) if y.patch.startswith(spec.body_patch_name)]
    if yplus:
        outcome.yplus_min = yplus[0].y_min
        outcome.yplus_max = yplus[0].y_max
        outcome.yplus_mean = yplus[0].y_mean
        low, high = criteria.yplus_band
        if not yplus[0].mean_within(low, high):
            outcome.notes.append(
                f"mean y+ {yplus[0].y_mean:.0f} is outside the wall-function band "
                f"[{low:g}, {high:g}]"
            )
        elif not yplus[0].fully_within(low, high):
            outcome.notes.append(
                f"y+ spans {yplus[0].y_min:.0f}-{yplus[0].y_max:.0f}; the mean is in "
                f"band but parts of the surface are not"
            )

    log_path = case_dir.parent / f"{case_dir.name}.logs"
    for candidate in sorted(log_path.glob("mesh_attempt*.log")):
        stats = parse_check_mesh(candidate)
        if stats.n_cells:
            outcome.n_cells = stats.n_cells
            outcome.max_non_ortho = stats.max_non_ortho
            outcome.max_skewness = stats.max_skewness
    if outcome.n_cells is None:
        patches = read_boundary_patches(case_dir)
        outcome.notes.append(f"could not parse checkMesh; patches={patches}")

    if not result.converged:
        outcome.state = CaseState.UNCONVERGED
        outcome.notes.append("no Cd assigned: run did not meet convergence criteria")
        return outcome

    outcome.cd = result.cd
    outcome.cl = result.cl

    if not reference.citable:
        outcome.state = CaseState.NO_REFERENCE
        outcome.notes.append(
            "converged, but the reference value is "
            f"{reference.status.value}; cannot be scored"
        )
        return outcome

    ref_value = references.require_citable(reference)
    outcome.error_percent = 100.0 * (result.cd - ref_value) / ref_value
    outcome.within_tolerance = abs(outcome.error_percent) <= criteria.max_cd_error_percent
    outcome.state = CaseState.SCORED
    return outcome


def evaluate_ahmed(
    runs_dir: Path,
    criteria: GateCriteria,
    angles: Sequence[float] = (25.0, 35.0),
    levels: Sequence[AhmedMeshLevel] = DEFAULT_LEVELS,
    reference_overrides: dict[float, float] | None = None,
) -> tuple[list[CaseOutcome], dict[str, GciResult]]:
    """Score every Ahmed case and run the grid-convergence study per angle."""
    outcomes: list[CaseOutcome] = []
    gci_results: dict[str, GciResult] = {}

    for angle in angles:
        try:
            reference = references.get_reference(angle, "Cd", reference_overrides)
        except ReferenceDataError as exc:
            log.warning("no reference for angle", extra={"angle": angle, "error": str(exc)})
            reference = references.ExperimentalReference(
                quantity="Cd",
                slant_angle_deg=angle,
                value=None,
                status=references.ReferenceStatus.UNVERIFIED,
                source=str(exc),
            )

        per_angle: list[tuple[str, CaseOutcome, float]] = []
        for level in levels:
            spec, geom = build_spec(angle, level, stl_dir=runs_dir / "stl")
            case_dir = runs_dir / spec.name
            outcome = _load_case_outcome(
                case_dir, spec, geom, level.name, reference, criteria
            )
            outcomes.append(outcome)

            lo, hi, _, _ = background_grid(spec)
            volume = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])
            per_angle.append((level.name, outcome, volume))

        # Only converged solutions may enter the study. Take the three finest
        # of them: a Richardson extrapolation built on an unconverged grid
        # measures iterative error, not discretisation error.
        converged = [
            (name, o, vol)
            for name, o, vol in per_angle
            if o.cd is not None and o.n_cells
        ]
        usable = sorted(converged, key=lambda t: -(t[1].n_cells or 0))[:3]
        skipped = [name for name, o, _ in per_angle if (name, o) not in
                   [(n, oo) for n, oo, _ in usable]]
        if len(usable) == 3:
            ordered = usable  # already finest-first
            if skipped:
                log.info(
                    "grid convergence uses a subset",
                    extra={"angle": angle, "used": [n for n, _, _ in usable],
                           "excluded": skipped},
                )
            grids = [
                Grid(
                    name=name,
                    n_cells=int(o.n_cells),  # type: ignore[arg-type]
                    domain_volume_m3=vol,
                    value=float(o.cd),  # type: ignore[arg-type]
                )
                for name, o, vol in ordered
            ]
            gci_results[f"{angle:g}deg"] = grid_convergence(grids[0], grids[1], grids[2])
        else:
            log.warning(
                "grid convergence skipped",
                extra={"angle": angle, "usable_grids": len(usable)},
            )

    return outcomes, gci_results


def evaluate_drivaerml(
    reference_runs: Sequence[DrivAerMLRun],
    results_dir: Path | None = None,
) -> list[CaseOutcome]:
    """Score the DrivAerML cases.

    Reference coefficients are always loaded; a case is only SCORED if a
    corresponding own-pipeline result exists in ``results_dir``.
    """
    outcomes: list[CaseOutcome] = []
    for ref in reference_runs:
        outcome = CaseOutcome(
            name=f"drivaerml_run_{ref.run_id}",
            family="drivaerml",
            state=CaseState.NOT_RUN,
            reference_value=ref.cd,
            reference_source=DATASET_CITATION,
            reference_status="PRIMARY",
            notes=[
                f"reference aRef={ref.a_ref_m2:.3f} m^2, lRef={ref.l_ref_m:.3f} m, "
                f"CofR={ref.cofr}",
            ],
        )
        result_file = (
            (results_dir / f"drivaerml_run_{ref.run_id}.result.json")
            if results_dir
            else None
        )
        if result_file and result_file.is_file():
            payload = json.loads(result_file.read_text())
            outcome.cd = payload.get("cd")
            outcome.cl = payload.get("cl")
            outcome.n_cells = payload.get("n_cells")
            outcome.converged = bool(payload.get("converged"))
            outcome.convergence_reason = payload.get("reason", "")
            if not outcome.converged:
                outcome.state = CaseState.UNCONVERGED
                outcome.cd = outcome.cl = None
            elif outcome.cd is not None:
                outcome.error_percent = 100.0 * (outcome.cd - ref.cd) / ref.cd
                outcome.within_tolerance = abs(outcome.error_percent) <= 5.0
                outcome.state = CaseState.SCORED
        else:
            outcome.notes.append(
                "own-pipeline CFD not executed for this run; reference value "
                "loaded but nothing to compare against"
            )
        outcomes.append(outcome)
    return outcomes


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman rank correlation between two equal-length sequences."""
    if len(a) != len(b) or len(a) < 2:
        return float("nan")

    def ranks(values: Sequence[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            average = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                out[order[k]] = average
            i = j + 1
        return out

    ra, rb = ranks(a), ranks(b)
    n = len(ra)
    mean_a = sum(ra) / n
    mean_b = sum(rb) / n
    num = sum((x - mean_a) * (y - mean_b) for x, y in zip(ra, rb))
    den = math.sqrt(
        sum((x - mean_a) ** 2 for x in ra) * sum((y - mean_b) ** 2 for y in rb)
    )
    return num / den if den else float("nan")


def decide(
    ahmed: list[CaseOutcome],
    drivaerml: list[CaseOutcome],
    gci: dict[str, GciResult],
    criteria: GateCriteria,
) -> tuple[str, list[str], list[str]]:
    """Apply the acceptance criteria. Returns ``(status, blocking, caveats)``."""
    blocking: list[str] = []
    caveats: list[str] = []

    for angle in criteria.required_ahmed_angles:
        matching = [o for o in ahmed if o.slant_angle_deg == angle]
        if not matching:
            blocking.append(f"Ahmed {angle:g} deg: no cases present")
            continue
        finest = max(
            (o for o in matching if o.n_cells), key=lambda o: o.n_cells or 0, default=None
        )
        if finest is None:
            blocking.append(f"Ahmed {angle:g} deg: no case produced a mesh")
            continue
        if finest.state is CaseState.NOT_RUN:
            blocking.append(f"Ahmed {angle:g} deg: CFD not executed")
        elif finest.state is CaseState.UNCONVERGED:
            blocking.append(
                f"Ahmed {angle:g} deg ({finest.level}): unconverged - "
                f"{finest.convergence_reason}"
            )
        elif finest.state is CaseState.NO_REFERENCE:
            blocking.append(
                f"Ahmed {angle:g} deg: no citable reference value, cannot be scored "
                "(supply one via the validation config)"
            )
        elif not finest.within_tolerance:
            blocking.append(
                f"Ahmed {angle:g} deg ({finest.level}): Cd error "
                f"{finest.error_percent:+.2f}% exceeds "
                f"+/-{criteria.max_cd_error_percent:g}%"
            )

    # Directional trend. The Ahmed body has a drag crisis just above 30 degrees:
    # experimentally Cd rises to a peak near 30 deg and then falls sharply, so
    # Cd(35 deg) must come out clearly below Cd(25 deg). Reproducing the trend is
    # a stronger test of the turbulence model than matching either value alone,
    # because it requires predicting the switch from a reattached slant flow to
    # a fully separated one.
    finest_by_angle: dict[float, CaseOutcome] = {}
    for outcome in ahmed:
        if outcome.cd is None or outcome.slant_angle_deg is None:
            continue
        angle = outcome.slant_angle_deg
        best = finest_by_angle.get(angle)
        if best is None or (outcome.n_cells or 0) > (best.n_cells or 0):
            finest_by_angle[angle] = outcome

    if 25.0 in finest_by_angle and 35.0 in finest_by_angle:
        cd25 = finest_by_angle[25.0].cd
        cd35 = finest_by_angle[35.0].cd
        assert cd25 is not None and cd35 is not None
        if cd35 >= cd25:
            blocking.append(
                f"directional trend wrong: Cd(35 deg) = {cd35:.4f} is not below "
                f"Cd(25 deg) = {cd25:.4f}. Experiment shows a sharp drop across "
                "the drag crisis above 30 degrees; the setup does not reproduce "
                "the separation change that causes it"
            )
        else:
            caveats.append(
                f"directional trend correct: Cd falls from {cd25:.4f} at 25 deg "
                f"to {cd35:.4f} at 35 deg"
            )

    for key, result in gci.items():
        if not math.isfinite(result.gci_fine_percent):
            caveats.append(f"GCI for {key} could not be computed ({result.kind.value})")
            continue
        if result.gci_fine_percent > criteria.max_gci_percent:
            blocking.append(
                f"grid convergence {key}: GCI on the finest grid is "
                f"{result.gci_fine_percent:.2f}%, above the "
                f"{criteria.max_gci_percent:g}% limit"
            )
        if not result.reliable:
            caveats.append(
                f"grid convergence {key}: {result.kind.value}, apparent order "
                f"{result.apparent_order:.2f}, asymptotic ratio "
                f"{result.asymptotic_ratio:.3f} - uncertainty estimate is not "
                "trustworthy at face value"
            )

    scored_drivaer = [o for o in drivaerml if o.state is CaseState.SCORED]
    if len(scored_drivaer) < criteria.required_drivaerml_runs:
        blocking.append(
            f"DrivAerML: {len(scored_drivaer)} of "
            f"{criteria.required_drivaerml_runs} required runs reproduced with the "
            "own pipeline"
        )
    else:
        computed = [o.cd for o in scored_drivaer if o.cd is not None]
        reference = [o.reference_value for o in scored_drivaer if o.reference_value]
        rho = spearman(computed, reference)
        caveats.append(f"DrivAerML Cd rank correlation (Spearman) = {rho:.3f}")
        if rho < 0.85:
            blocking.append(
                f"DrivAerML: rank correlation {rho:.3f} below 0.85; the pipeline "
                "does not order these geometries correctly"
            )

    status = "FAIL" if blocking else "PASS"
    return status, blocking, caveats


def record(db: ProvenanceDB, outcome: GateOutcome, report_path: Path | None) -> int:
    """Write the gate outcome to the provenance database."""
    gate_id = db.start_gate(
        code_version=outcome.code_version,
        config_hash=outcome.config_hash,
        solver_version=outcome.solver_version,
    )
    for case in [*outcome.ahmed, *outcome.drivaerml]:
        db.record_gate_case(
            gate_run_id=gate_id,
            case_name=case.name,
            family=case.family,
            converged=case.converged,
            reference_value=case.reference_value,
            reference_source=case.reference_source,
            computed_value=case.cd,
            error_percent=case.error_percent,
            within_tolerance=case.within_tolerance,
            n_cells=case.n_cells,
            detail=case.as_dict(),
        )
    db.finish_gate(
        gate_run_id=gate_id,
        status="PASS" if outcome.passed else "FAIL",
        summary={
            "blocking_reasons": outcome.blocking_reasons,
            "caveats": outcome.caveats,
            "gci": {k: v.as_dict() for k, v in outcome.gci.items()},
        },
        report_path=str(report_path) if report_path else None,
    )
    return gate_id


def build_config_hash(criteria: GateCriteria) -> str:
    return config_hash(
        {
            "max_cd_error_percent": criteria.max_cd_error_percent,
            "yplus_band": list(criteria.yplus_band),
            "required_ahmed_angles": list(criteria.required_ahmed_angles),
            "required_drivaerml_runs": criteria.required_drivaerml_runs,
            "max_gci_percent": criteria.max_gci_percent,
        }
    )


def standard_caveats() -> list[str]:
    """Caveats that always apply to this gate and must appear in the report."""
    return [
        REFERENCE_METHOD_NOTE,
        "Ahmed-body cases use a stationary no-slip floor to match the fixed-floor "
        "wind tunnel of the reference experiments. Vehicle cases use a moving "
        "ground. The gate therefore validates the solver, turbulence model and "
        "meshing methodology, not the moving-ground boundary condition itself.",
        "The Ahmed body geometry is built as the intersection of two extruded "
        "profiles, so the front corner blend is the intersection of two "
        "cylindrical roundings rather than a true spherical corner patch.",
        "Support stilts are not modelled. The wind-tunnel model is stilt-mounted "
        "and the published drag coefficients include their interference drag.",
        "The 25 degree Ahmed configuration sits close to the critical slant angle "
        "where the flow switches between reattached and fully separated. Steady "
        "RANS with k-omega SST is known to predict this transition poorly, so "
        "agreement at 25 degrees is a weaker validation signal than it appears.",
    ]
