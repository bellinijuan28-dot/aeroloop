"""Force-coefficient extraction and convergence assessment.

Convergence is never declared on residuals alone. A steady RANS solution of a
bluff body routinely drives residuals down while the integrated forces are still
drifting or limit-cycling; the drag coefficient is the quantity of interest, so
the drag coefficient is what has to be stationary. Three independent conditions
must hold together, and a run that fails any of them is ``INVALID`` -- it is not
assigned a Cd at all.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aeroloop.errors import ConvergenceError, SolverError
from aeroloop.logging_setup import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class ConvergenceCriteria:
    """Thresholds defining a converged steady run.

    Attributes:
        window_fraction: Fraction of the run, measured from the end, used as the
            averaging window.
        min_window: Minimum number of iterations in the averaging window.
        max_relative_drift: Maximum allowed change in the windowed mean of Cd
            across the window, relative to the mean itself. Catches a solution
            that is still slowly marching.
        max_relative_oscillation: Maximum allowed standard deviation of Cd over
            the window, relative to the mean. Catches limit-cycle behaviour.
        max_residual: Maximum allowed final initial-residual for any solved
            field.
    """

    window_fraction: float = 0.25
    min_window: int = 100
    max_relative_drift: float = 0.005
    max_relative_oscillation: float = 0.005
    max_residual: float = 1e-3


@dataclass(frozen=True)
class ForceResult:
    """Windowed force coefficients for one run."""

    cd: float
    cl: float
    cd_std: float
    cl_std: float
    cd_drift: float
    n_iterations: int
    window: int
    max_final_residual: float
    converged: bool
    reason: str
    #: True when Cd is stationary over the averaging window, regardless of what
    #: the residuals did. A run can be force-stationary while its residuals sit
    #: on a plateau -- typical when a steady solver is applied to a genuinely
    #: unsteady wake. That is reported distinctly, and it is still not
    #: ``converged``: a steady solver that cannot reach a steady state has not
    #: solved the problem it was asked to solve.
    forces_stationary: bool = False

    def as_dict(self) -> dict[str, float | int | bool | str]:
        return {
            "cd": self.cd,
            "cl": self.cl,
            "cd_std": self.cd_std,
            "cl_std": self.cl_std,
            "cd_drift": self.cd_drift,
            "n_iterations": self.n_iterations,
            "window": self.window,
            "max_final_residual": self.max_final_residual,
            "converged": self.converged,
            "forces_stationary": self.forces_stationary,
            "reason": self.reason,
        }


def _find_dat(case_dir: Path, function: str, filename: str) -> Path:
    """Locate the newest ``postProcessing/<function>/<time>/<filename>``."""
    root = case_dir / "postProcessing" / function
    if not root.is_dir():
        raise SolverError(
            f"{function} output missing under {root}; the functionObject did not run"
        )
    candidates = sorted(root.glob(f"*/{filename}"), key=lambda p: float(p.parent.name))
    if not candidates:
        raise SolverError(f"no {filename} found under {root}")
    return candidates[-1]


def _to_float(token: str) -> float:
    """Convert a token to float, yielding NaN for non-numeric fields.

    OpenFOAM tables are not uniformly numeric: ``solverInfo.dat`` interleaves
    solver names (``smoothSolver``) and boolean flags (``false``) with the
    residual values. Discarding any row containing such a token would discard
    every row in the file.
    """
    try:
        return float(token)
    except ValueError:
        return float("nan")


def read_table(path: Path) -> tuple[list[str], np.ndarray]:
    """Read an OpenFOAM functionObject ``.dat`` file.

    Returns:
        ``(column_names, data)``. Column names come from the last comment line
        of the header, which is where OpenFOAM writes them. Non-numeric fields
        become NaN so that the numeric columns stay aligned with their names.
    """
    header: list[str] = []
    rows: list[list[float]] = []
    width = 0
    for line in path.read_text(errors="replace").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            tokens = stripped.lstrip("#").split()
            if tokens:
                header = tokens
            continue
        values = [_to_float(v) for v in stripped.split()]
        width = max(width, len(values))
        rows.append(values)

    if not rows:
        raise SolverError(f"{path} contains no data rows")
    # Ragged trailing rows can occur if the solver was killed mid-write.
    padded = [row + [float("nan")] * (width - len(row)) for row in rows if len(row) == width]
    if not padded:
        raise SolverError(f"{path} has no complete data rows (expected {width} columns)")
    data = np.asarray(padded, dtype=float)
    if len(header) != data.shape[1]:
        # Fall back to positional names rather than mislabel columns.
        header = ["Time"] + [f"col{i}" for i in range(1, data.shape[1])]
    return header, data


def read_coefficients(case_dir: Path, symmetry_factor: float = 1.0) -> dict[str, np.ndarray]:
    """Read the forceCoeffs time history.

    Args:
        case_dir: The OpenFOAM case directory.
        symmetry_factor: Multiplier applied to every coefficient. A half model
            integrates half the body while ``Aref`` is the full frontal area, so
            its coefficients must be scaled by 2 to be comparable with
            full-body reference data.
    """
    path = _find_dat(case_dir, "forceCoeffs", "coefficient.dat")
    header, data = read_table(path)
    out: dict[str, np.ndarray] = {}
    for i, name in enumerate(header):
        column = data[:, i]
        out[name] = column if name.lower() in {"time", "iteration"} else column * symmetry_factor
    if "Time" not in out:
        raise SolverError(f"{path} has no Time column (header: {header})")
    return out


def read_final_residuals(case_dir: Path) -> dict[str, float]:
    """Read the last initial-residual of each solved field from solverInfo."""
    try:
        path = _find_dat(case_dir, "solverInfo", "solverInfo.dat")
    except SolverError:
        return {}
    header, data = read_table(path)
    final = data[-1]
    return {
        name[: -len("_initial")]: float(final[i])
        for i, name in enumerate(header)
        if name.endswith("_initial")
    }


@dataclass(frozen=True)
class YPlusStats:
    """Wall-resolution statistics on a patch, from the ``yPlus`` functionObject."""

    patch: str
    y_min: float
    y_max: float
    y_mean: float

    def mean_within(self, low: float, high: float) -> bool:
        """Whether the *mean* y+ sits inside the wall-function validity band."""
        return math.isfinite(self.y_mean) and low <= self.y_mean <= high

    def fully_within(self, low: float, high: float) -> bool:
        """Whether the entire y+ range sits inside the band."""
        return (
            math.isfinite(self.y_min)
            and math.isfinite(self.y_max)
            and low <= self.y_min
            and self.y_max <= high
        )


def read_yplus(case_dir: Path, patch_prefix: str | None = None) -> list[YPlusStats]:
    """Read the last recorded y+ statistics for each wall patch.

    Wall functions are only valid in a limited y+ band. Reporting the achieved
    y+ is part of validating the setup: a Cd computed at y+ far outside the
    band is not wrong by accident, it is outside the model's stated range.
    """
    try:
        path = _find_dat(case_dir, "yPlus", "yPlus.dat")
    except SolverError:
        return []

    header, _ = read_table(path)
    del header
    rows: list[YPlusStats] = []
    last_time: str | None = None
    for line in path.read_text(errors="replace").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) < 5:
            continue
        time_token, patch = parts[0], parts[1]
        if last_time != time_token:
            rows = []
            last_time = time_token
        try:
            y_min, y_max, y_mean = (float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            continue
        if patch_prefix and not patch.startswith(patch_prefix):
            continue
        rows.append(YPlusStats(patch=patch, y_min=y_min, y_max=y_max, y_mean=y_mean))
    return rows


def _column(coeffs: dict[str, np.ndarray], *names: str) -> np.ndarray:
    for name in names:
        if name in coeffs:
            return coeffs[name]
    raise SolverError(
        f"none of {names} present in forceCoeffs output (have: {sorted(coeffs)})"
    )


def assess(
    case_dir: Path,
    symmetry_factor: float = 1.0,
    criteria: ConvergenceCriteria | None = None,
) -> ForceResult:
    """Compute windowed force coefficients and decide whether the run converged.

    Returns:
        A :class:`ForceResult`. Inspect ``converged``; a False result carries the
        reason and must not be treated as a physical answer.
    """
    criteria = criteria or ConvergenceCriteria()
    coeffs = read_coefficients(case_dir, symmetry_factor)

    time = coeffs["Time"]
    cd = _column(coeffs, "Cd", "cd")
    cl = _column(coeffs, "Cl", "cl")

    n = len(time)
    window = max(criteria.min_window, int(round(n * criteria.window_fraction)))
    window = min(window, n)

    tail_cd = cd[-window:]
    tail_cl = cl[-window:]
    cd_mean = float(np.mean(tail_cd))
    cl_mean = float(np.mean(tail_cl))
    cd_std = float(np.std(tail_cd))
    cl_std = float(np.std(tail_cl))

    # Drift: difference between the mean of the first and second half of the
    # window. A stationary signal has both halves at the same level.
    half = max(1, window // 2)
    drift = float(abs(np.mean(tail_cd[-half:]) - np.mean(tail_cd[:half])))
    denom = abs(cd_mean) if abs(cd_mean) > 1e-12 else 1.0
    rel_drift = drift / denom
    rel_osc = cd_std / denom

    residuals = read_final_residuals(case_dir)
    max_residual = max(residuals.values()) if residuals else float("nan")

    force_problems: list[str] = []
    problems: list[str] = []
    if n < criteria.min_window:
        problems.append(f"only {n} iterations recorded (need >= {criteria.min_window})")
    if not math.isfinite(cd_mean):
        problems.append("Cd is not finite")
    if rel_drift > criteria.max_relative_drift:
        force_problems.append(
            f"Cd still drifting: {rel_drift:.2%} across the window "
            f"(limit {criteria.max_relative_drift:.2%})"
        )
    if rel_osc > criteria.max_relative_oscillation:
        force_problems.append(
            f"Cd oscillating: sigma/mean {rel_osc:.2%} "
            f"(limit {criteria.max_relative_oscillation:.2%})"
        )
    problems.extend(force_problems)
    if residuals and max_residual > criteria.max_residual:
        worst = max(residuals, key=lambda k: residuals[k])
        problems.append(
            f"residual for {worst} is {max_residual:.2e} "
            f"(limit {criteria.max_residual:.1e})"
        )
    if not residuals:
        problems.append("no solverInfo residual data found")

    converged = not problems
    stationary = not force_problems and n >= criteria.min_window and math.isfinite(cd_mean)
    if stationary and not converged:
        problems.append(
            "Cd is stationary but the solver did not converge: a steady solver "
            "that cannot reach a steady state has not solved the problem "
            "(consider URANS with time averaging)"
        )
    result = ForceResult(
        cd=cd_mean,
        cl=cl_mean,
        cd_std=cd_std,
        cl_std=cl_std,
        cd_drift=rel_drift,
        n_iterations=n,
        window=window,
        max_final_residual=max_residual,
        converged=converged,
        forces_stationary=stationary,
        reason="converged" if converged else "; ".join(problems),
    )
    log.info(
        "convergence assessed",
        extra={
            "case_dir": str(case_dir),
            **result.as_dict(),
        },
    )
    return result


@dataclass(frozen=True)
class TransientCriteria:
    """Thresholds defining a statistically converged time average.

    Deliberately *not* the steady criteria. Two of those do not transfer:

    * Oscillation of Cd is not an error here, it is the physics -- a shedding
      wake genuinely produces a fluctuating drag. Rejecting a run for it would
      reject every correct URANS result. The standard deviation is reported as
      the amplitude of the fluctuation, never used as a pass/fail test.
    * Per-timestep residuals say nothing about whether the *average* has
      settled. What matters is that the running mean has stopped moving.

    Attributes:
        min_samples: Minimum number of samples inside the averaging window.
        max_mean_drift: Maximum permitted difference between the mean of the
            first and second halves of the averaging window, relative to the
            overall mean. This is the statistical-convergence test.
        min_flow_throughs: Minimum number of body-length convective times the
            averaging window must span. Averaging over less than a few shedding
            cycles produces a mean that depends on where the window happens to
            start.
    """

    min_samples: int = 300
    max_mean_drift: float = 0.005
    min_flow_throughs: float = 5.0


def assess_transient(
    case_dir: Path,
    averaging_start_s: float,
    body_length_m: float,
    u_inf_m_s: float,
    symmetry_factor: float = 1.0,
    criteria: TransientCriteria | None = None,
) -> ForceResult:
    """Time-average a URANS run and decide whether the average has settled.

    Args:
        case_dir: The OpenFOAM case directory.
        averaging_start_s: Samples before this physical time are discarded as
            startup transient.
        body_length_m: Reference length used to form the convective time.
        u_inf_m_s: Freestream speed.
        symmetry_factor: Coefficient multiplier for a half model.
        criteria: Acceptance thresholds.

    Returns:
        A :class:`ForceResult` whose ``cd`` is the time-averaged coefficient and
        whose ``cd_std`` is the amplitude of the physical fluctuation, not an
        error bar on the mean.
    """
    criteria = criteria or TransientCriteria()
    coeffs = read_coefficients(case_dir, symmetry_factor)

    time = coeffs["Time"]
    cd = _column(coeffs, "Cd", "cd")
    cl = _column(coeffs, "Cl", "cl")

    mask = time >= averaging_start_s
    n_window = int(mask.sum())
    problems: list[str] = []

    if n_window == 0:
        return ForceResult(
            cd=float("nan"), cl=float("nan"), cd_std=float("nan"),
            cl_std=float("nan"), cd_drift=float("nan"),
            n_iterations=len(time), window=0, max_final_residual=float("nan"),
            converged=False, forces_stationary=False,
            reason=(
                f"no samples after averaging_start_s={averaging_start_s:g} s; "
                f"the run ended at t={float(time[-1]):g} s"
            ),
        )

    tail_cd = cd[mask]
    tail_cl = cl[mask]
    cd_mean = float(np.mean(tail_cd))
    cl_mean = float(np.mean(tail_cl))
    cd_std = float(np.std(tail_cd))
    cl_std = float(np.std(tail_cl))

    half = max(1, n_window // 2)
    drift = float(abs(np.mean(tail_cd[-half:]) - np.mean(tail_cd[:half])))
    denom = abs(cd_mean) if abs(cd_mean) > 1e-12 else 1.0
    rel_drift = drift / denom

    span_s = float(time[-1] - averaging_start_s)
    convective_s = body_length_m / u_inf_m_s
    flow_throughs = span_s / convective_s if convective_s > 0 else 0.0

    if n_window < criteria.min_samples:
        problems.append(
            f"only {n_window} samples in the averaging window "
            f"(need >= {criteria.min_samples})"
        )
    if flow_throughs < criteria.min_flow_throughs:
        problems.append(
            f"averaging window spans {flow_throughs:.1f} convective times "
            f"(need >= {criteria.min_flow_throughs:g})"
        )
    if not math.isfinite(cd_mean):
        problems.append("time-averaged Cd is not finite")
    if rel_drift > criteria.max_mean_drift:
        problems.append(
            f"time-averaged Cd has not settled: the two halves of the window "
            f"differ by {rel_drift:.2%} (limit {criteria.max_mean_drift:.2%})"
        )

    converged = not problems
    result = ForceResult(
        cd=cd_mean,
        cl=cl_mean,
        cd_std=cd_std,
        cl_std=cl_std,
        cd_drift=rel_drift,
        n_iterations=len(time),
        window=n_window,
        max_final_residual=float("nan"),
        converged=converged,
        forces_stationary=converged,
        reason="converged" if converged else "; ".join(problems),
    )
    log.info(
        "transient convergence assessed",
        extra={
            "case_dir": str(case_dir),
            "averaging_start_s": averaging_start_s,
            "flow_throughs": flow_throughs,
            "cd_fluctuation_percent": 100.0 * cd_std / denom,
            **result.as_dict(),
        },
    )
    return result


def require_converged(
    case_dir: Path,
    symmetry_factor: float = 1.0,
    criteria: ConvergenceCriteria | None = None,
) -> ForceResult:
    """Like :func:`assess`, but raise if the run did not converge.

    Raises:
        ConvergenceError: Always, when the run is not converged. The design is
            INVALID and must not be given a drag coefficient.
    """
    result = assess(case_dir, symmetry_factor, criteria)
    if not result.converged:
        raise ConvergenceError(f"{case_dir}: {result.reason}")
    return result
