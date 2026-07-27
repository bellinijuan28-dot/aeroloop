"""Generation of parameterised OpenFOAM cases.

Every OpenFOAM dictionary is written from code. There are no hand-edited case
directories anywhere in this repository: a case is a pure function of its
configuration, which is what makes a run reproducible and what lets the
provenance database identify a setup by hashing its configuration.

Targets OpenFOAM v2406 (ESI). File naming follows the ESI convention
(``constant/transportProperties``, ``constant/turbulenceProperties``), verified
against the shipped ``incompressible/simpleFoam/motorBike`` tutorial.
"""

from __future__ import annotations

import math
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from aeroloop.errors import ConfigError
from aeroloop.logging_setup import get_logger

log = get_logger(__name__)

_HEADER = """\
/*--------------------------------*- C++ -*----------------------------------*\\
| aeroloop generated case -- do not edit by hand                              |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    object      {obj};
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

"""

GroundType = Literal["stationary", "moving"]


@dataclass(frozen=True)
class FlowConditions:
    """Freestream and fluid state.

    Attributes:
        u_inf_m_s: Freestream speed, m/s.
        nu_m2_s: Kinematic viscosity, m^2/s. Air at 20 C, 1 atm is 1.5e-5.
        rho_kg_m3: Density, kg/m^3. Recorded for reporting and for converting
            kinematic pressure to Pa; force *coefficients* are computed with
            ``rhoInf 1`` because ``simpleFoam`` solves for kinematic pressure.
        turbulence_intensity: Freestream turbulence intensity as a fraction
            (0.002 = 0.2%, typical of a good wind tunnel).
        turbulence_length_scale_m: Freestream turbulent length scale, m.
    """

    u_inf_m_s: float
    nu_m2_s: float = 1.5e-5
    rho_kg_m3: float = 1.205
    turbulence_intensity: float = 0.002
    turbulence_length_scale_m: float = 0.01

    @property
    def k_m2_s2(self) -> float:
        """Freestream turbulent kinetic energy, m^2/s^2."""
        return 1.5 * (self.u_inf_m_s * self.turbulence_intensity) ** 2

    @property
    def omega_1_s(self) -> float:
        """Freestream specific dissipation rate, 1/s."""
        c_mu = 0.09
        return float(math.sqrt(self.k_m2_s2) / (c_mu**0.25 * self.turbulence_length_scale_m))

    def reynolds(self, length_m: float) -> float:
        return self.u_inf_m_s * length_m / self.nu_m2_s


@dataclass(frozen=True)
class Domain:
    """Farfield box, expressed in multiples of the reference body length.

    Defaults follow the aeroloop specification: 3 lengths upstream, 8
    downstream, 5 to the side and above. A half-model is used, with the
    symmetry plane at ``y = 0``.
    """

    upstream_lengths: float = 3.0
    downstream_lengths: float = 8.0
    side_lengths: float = 5.0
    top_lengths: float = 5.0
    half_model: bool = True

    def bounds(self, body_length_m: float, body_x0: float, body_x1: float,
               half_width_m: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Return ``(min_corner, max_corner)`` of the farfield box, metres."""
        lo = (
            body_x0 - self.upstream_lengths * body_length_m,
            0.0 if self.half_model else -self.side_lengths * body_length_m,
            0.0,
        )
        hi = (
            body_x1 + self.downstream_lengths * body_length_m,
            self.side_lengths * body_length_m,
            self.top_lengths * body_length_m,
        )
        if not self.half_model:
            lo = (lo[0], -self.side_lengths * body_length_m, lo[2])
        del half_width_m  # kept for signature stability with asymmetric bodies
        return lo, hi


@dataclass(frozen=True)
class RefinementBox:
    """An axis-aligned box of extra volume refinement.

    Coordinates are absolute, in metres. ``level`` is the snappyHexMesh
    refinement level applied inside the box.
    """

    name: str
    min_corner: tuple[float, float, float]
    max_corner: tuple[float, float, float]
    level: int


@dataclass(frozen=True)
class MeshSpec:
    """snappyHexMesh controls.

    Attributes:
        base_cell_m: Background (blockMesh) cell size, metres.
        surface_level_min / surface_level_max: Surface refinement band on the body.
        n_layers: Number of prism layers.
        final_layer_relative: Thickness of the outermost layer relative to the
            local surface cell size.
        expansion_ratio: Layer-to-layer growth ratio.
        refinement_boxes: Extra volume refinement regions (wake, underbody).
        feature_angle_deg: Angle above which an edge is treated as a feature.
    """

    base_cell_m: float
    surface_level_min: int = 3
    surface_level_max: int = 4
    n_layers: int = 3
    final_layer_relative: float = 0.5
    expansion_ratio: float = 1.2
    min_thickness_relative: float = 0.05
    refinement_boxes: tuple[RefinementBox, ...] = ()
    feature_angle_deg: float = 30.0
    n_cells_between_levels: int = 3


@dataclass(frozen=True)
class SolverSpec:
    """simpleFoam run controls."""

    end_iteration: int = 1500
    write_interval: int = 500
    n_processors: int = 4
    potential_flow_init: bool = True
    #: Explicit non-orthogonal correctors applied per SIMPLE iteration.
    #: snappyHexMesh routinely produces cells with 50-65 degree non-orthogonality
    #: around a snapped surface. With zero correctors the non-orthogonal part of
    #: the Laplacian is simply dropped, which leaves a residual floor the solver
    #: can never get below: the pressure residual plateaus while the flow field
    #: is still wrong. Two correctors clears that floor at ~10% extra cost.
    n_non_orthogonal_correctors: int = 2
    #: Use SIMPLEC (``consistent yes``), which tolerates far less pressure
    #: under-relaxation and converges deeper on external-aerodynamics cases.
    consistent: bool = True
    #: SIMPLE residualControl, i.e. when OpenFOAM stops early.
    #:
    #: Deliberately tighter than the convergence criteria applied afterwards.
    #: At 1e-5 a run could satisfy residualControl and stop while its drag
    #: coefficient was still drifting ~1% per window -- the solver declaring
    #: victory on residuals alone, which is exactly what this project refuses to
    #: do. Stopping is governed by residuals, but acceptance is governed by the
    #: forces, so the stopping rule must be the stricter of the two.
    residual_control: dict[str, float] = field(
        default_factory=lambda: {"p": 1e-6, "U": 1e-6, "k": 1e-6, "omega": 1e-6}
    )
    #: Under-relaxation factors. Defaults are tuned for SIMPLEC
    #: (``consistent = True``), which needs little or no pressure relaxation.
    #: Classic SIMPLE diverges with these values -- see :meth:`__post_init__`.
    relaxation: dict[str, float] = field(
        default_factory=lambda: {
            "p": 1.0,
            "U": 0.9,
            "k": 0.9,
            "omega": 0.9,
        }
    )

    def __post_init__(self) -> None:
        p_relax = self.relaxation.get("p", 1.0)
        if not self.consistent and p_relax > 0.4:
            raise ConfigError(
                f"classic SIMPLE (consistent=False) with a pressure relaxation of "
                f"{p_relax} will diverge; use <= 0.4, or set consistent=True to "
                "run SIMPLEC"
            )
        if self.n_non_orthogonal_correctors < 0:
            raise ConfigError("n_non_orthogonal_correctors must be >= 0")


@dataclass(frozen=True)
class TransientSpec:
    """pimpleFoam (URANS) run controls.

    Used where a steady solver cannot represent the flow. The Ahmed body above
    its critical slant angle is exactly that case: the wake sheds, the steady
    solver never reaches a steady state, and the drag coefficient it reports is
    wherever the iteration happened to stop. URANS integrates in time and the
    reported coefficient is a time average over a window that excludes the
    startup transient.

    Attributes:
        end_time_s: Physical end time, seconds.
        averaging_start_s: Time after which samples enter the average. Anything
            before this is startup transient and is discarded outright.
        initial_delta_t_s: Starting timestep; adjusted at runtime to hold
            ``max_courant``.
        max_courant: Target maximum Courant number. PIMPLE with outer
            correctors is stable above 1, unlike a purely explicit scheme.
        n_outer_correctors: PIMPLE outer iterations per timestep. 1 degenerates
            to PISO and needs a much smaller timestep.
    """

    end_time_s: float = 1.0
    averaging_start_s: float = 0.3
    initial_delta_t_s: float = 1.0e-4
    max_courant: float = 5.0
    write_interval_s: float = 0.25
    n_outer_correctors: int = 2
    n_correctors: int = 1
    n_non_orthogonal_correctors: int = 1
    n_processors: int = 4
    potential_flow_init: bool = True
    relaxation: dict[str, float] = field(
        default_factory=lambda: {
            "p": 0.3,
            "U": 0.7,
            "k": 0.7,
            "omega": 0.7,
        }
    )

    def __post_init__(self) -> None:
        if self.averaging_start_s >= self.end_time_s:
            raise ConfigError(
                f"averaging_start_s ({self.averaging_start_s}) must be before "
                f"end_time_s ({self.end_time_s}); otherwise no samples are averaged"
            )
        if self.n_outer_correctors < 1:
            raise ConfigError("n_outer_correctors must be >= 1")

    def flow_throughs(self, body_length_m: float, u_inf_m_s: float) -> float:
        """Number of body-length convective times inside the averaging window."""
        convective = body_length_m / u_inf_m_s
        return (self.end_time_s - self.averaging_start_s) / convective


@dataclass(frozen=True)
class ForceCoeffSpec:
    """forceCoeffs functionObject settings.

    ``a_ref_m2`` and ``l_ref_m`` must match the convention of whatever reference
    data the result will be compared against. Getting these wrong rescales every
    coefficient by a constant factor, which is the single easiest way to produce
    confidently wrong validation numbers.
    """

    a_ref_m2: float
    l_ref_m: float
    cofr: tuple[float, float, float]
    patches: tuple[str, ...]
    #: Multiplier applied to raw forces. A half (symmetry) model integrates half
    #: the body, so its coefficients must be doubled to compare against
    #: full-body reference data.
    symmetry_factor: float = 1.0


@dataclass(frozen=True)
class CaseSpec:
    """Everything needed to write one OpenFOAM case."""

    name: str
    stl_path: Path
    body_patch_name: str
    body_length_m: float
    body_bounds: tuple[tuple[float, float, float], tuple[float, float, float]]
    flow: FlowConditions
    mesh: MeshSpec
    forces: ForceCoeffSpec
    domain: Domain = field(default_factory=Domain)
    solver: SolverSpec = field(default_factory=SolverSpec)
    #: When set, the case runs pimpleFoam (URANS) instead of simpleFoam, and
    #: ``solver`` is used only for its processor count and potential-flow flag.
    transient: TransientSpec | None = None
    ground: GroundType = "stationary"
    yaw_deg: float = 0.0

    @property
    def is_transient(self) -> bool:
        return self.transient is not None

    @property
    def application(self) -> str:
        return "pimpleFoam" if self.is_transient else "simpleFoam"

    @property
    def n_processors(self) -> int:
        return (
            self.transient.n_processors if self.transient else self.solver.n_processors
        )

    def __post_init__(self) -> None:
        if self.yaw_deg != 0.0 and self.domain.half_model:
            raise ConfigError(
                f"case {self.name!r}: yaw_deg={self.yaw_deg} requires a full model "
                "(domain.half_model=False). Yaw breaks the lateral symmetry that "
                "the half model assumes."
            )


def _write(path: Path, cls: str, obj: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_HEADER.format(cls=cls, obj=obj) + body + "\n// ***\n")


def _vec(v: tuple[float, float, float]) -> str:
    return f"({v[0]:.9g} {v[1]:.9g} {v[2]:.9g})"


Vec3 = tuple[float, float, float]


def background_grid(spec: CaseSpec) -> tuple[Vec3, Vec3, tuple[int, int, int], Vec3]:
    """Return ``(lo, hi, counts, cell_size)`` of the blockMesh background grid.

    Shared by blockMeshDict and snappyHexMeshDict so the two can never disagree
    about where the background cells actually are.
    """
    (bx0, _, _), (bx1, _, _) = spec.body_bounds
    lo, hi = spec.domain.bounds(spec.body_length_m, bx0, bx1, 0.0)
    size = tuple(hi[i] - lo[i] for i in range(3))
    counts = tuple(max(1, int(round(size[i] / spec.mesh.base_cell_m))) for i in range(3))
    cell = tuple(size[i] / counts[i] for i in range(3))
    return lo, hi, counts, cell  # type: ignore[return-value]


def location_in_mesh(spec: CaseSpec) -> Vec3:
    """Pick a snappyHexMesh keep-point at an exact background cell centre.

    The point must be upstream of the body and, critically, must not lie on a
    background cell face: snappyHexMesh rejects an ambiguous point with
    "not inside the mesh or on a face or edge", and in parallel that aborts
    every rank. Snapping the point to a cell *centre* makes the choice
    deterministic and immune to any domain size or cell count.
    """
    lo, hi, counts, cell = background_grid(spec)
    (bx0, _, _), _ = spec.body_bounds

    def centre(axis: int, target: float) -> float:
        index = int((target - lo[axis]) / cell[axis])
        index = max(0, min(counts[axis] - 1, index))
        return lo[axis] + (index + 0.5) * cell[axis]

    return (
        centre(0, bx0 - 0.5 * spec.body_length_m),
        centre(1, lo[1] + 0.25 * (hi[1] - lo[1])),
        centre(2, lo[2] + 0.25 * (hi[2] - lo[2])),
    )


def write_block_mesh(case_dir: Path, spec: CaseSpec) -> tuple[int, int, int]:
    """Write ``system/blockMeshDict`` for the farfield box.

    Returns:
        The background cell counts ``(nx, ny, nz)``.
    """
    lo, hi, counts, _ = background_grid(spec)

    verts = [
        (lo[0], lo[1], lo[2]), (hi[0], lo[1], lo[2]), (hi[0], hi[1], lo[2]), (lo[0], hi[1], lo[2]),
        (lo[0], lo[1], hi[2]), (hi[0], lo[1], hi[2]), (hi[0], hi[1], hi[2]), (lo[0], hi[1], hi[2]),
    ]
    vtxt = "\n".join(f"    {_vec(v)}" for v in verts)

    side_type = "symmetryPlane" if spec.domain.half_model else "patch"
    side_name = "symmetry" if spec.domain.half_model else "sideMin"

    body = f"""\
scale   1;

vertices
(
{vtxt}
);

blocks
(
    hex (0 1 2 3 4 5 6 7) ({counts[0]} {counts[1]} {counts[2]}) simpleGrading (1 1 1)
);

edges ();

boundary
(
    inlet   {{ type patch;  faces ((0 4 7 3)); }}
    outlet  {{ type patch;  faces ((1 2 6 5)); }}
    ground  {{ type wall;   faces ((0 3 2 1)); }}
    top     {{ type patch;  faces ((4 5 6 7)); }}
    {side_name} {{ type {side_type}; faces ((0 1 5 4)); }}
    farfield {{ type patch; faces ((3 7 6 2)); }}
);

mergePatchPairs ();
"""
    _write(case_dir / "system" / "blockMeshDict", "dictionary", "blockMeshDict", body)
    log.info(
        "blockMesh written",
        extra={
            "case": spec.name,
            "domain_min": list(lo),
            "domain_max": list(hi),
            "background_cells": list(counts),
            "background_total": counts[0] * counts[1] * counts[2],
        },
    )
    return counts


def write_snappy(case_dir: Path, spec: CaseSpec) -> None:
    """Write ``system/snappyHexMeshDict`` and ``system/surfaceFeatureExtractDict``."""
    stl_name = spec.stl_path.name
    m = spec.mesh

    boxes = "\n".join(
        f"""\
    {b.name}
    {{
        type searchableBox;
        min {_vec(b.min_corner)};
        max {_vec(b.max_corner)};
    }}"""
        for b in m.refinement_boxes
    )
    box_refine = "\n".join(
        f"""\
        {b.name} {{ mode inside; levels (({b.level} {b.level})); }}"""
        for b in m.refinement_boxes
    )

    keep = location_in_mesh(spec)

    body = f"""\
castellatedMesh true;
snap            true;
addLayers       true;

geometry
{{
    {spec.body_patch_name}
    {{
        type triSurfaceMesh;
        file "{stl_name}";
    }}
{boxes}
}}

castellatedMeshControls
{{
    maxLocalCells       2000000;
    maxGlobalCells      20000000;
    minRefinementCells  10;
    maxLoadUnbalance    0.10;
    nCellsBetweenLevels {m.n_cells_between_levels};

    features
    (
        {{ file "{spec.stl_path.stem}.eMesh"; level {m.surface_level_max}; }}
    );

    refinementSurfaces
    {{
        {spec.body_patch_name}
        {{
            level ({m.surface_level_min} {m.surface_level_max});
            patchInfo {{ type wall; }}
        }}
    }}

    resolveFeatureAngle {m.feature_angle_deg};

    refinementRegions
    {{
{box_refine}
    }}

    locationInMesh {_vec(keep)};
    allowFreeStandingZoneFaces true;
}}

snapControls
{{
    nSmoothPatch    3;
    tolerance       2.0;
    nSolveIter      30;
    nRelaxIter      5;
    nFeatureSnapIter 10;
    implicitFeatureSnap false;
    explicitFeatureSnap true;
    multiRegionFeatureSnap false;
}}

addLayersControls
{{
    relativeSizes       true;
    layers
    {{
        "{spec.body_patch_name}.*"
        {{
            nSurfaceLayers {m.n_layers};
        }}
    }}
    expansionRatio      {m.expansion_ratio};
    finalLayerThickness {m.final_layer_relative};
    minThickness        {m.min_thickness_relative};
    nGrow               0;
    featureAngle        180;
    slipFeatureAngle    30;
    nRelaxIter          5;
    nSmoothSurfaceNormals 1;
    nSmoothNormals      3;
    nSmoothThickness    10;
    maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.3;
    minMedialAxisAngle  90;
    nBufferCellsNoExtrude 0;
    nLayerIter          50;
    nRelaxedIter        20;
}}

meshQualityControls
{{
    maxNonOrtho         65;
    maxBoundarySkewness 20;
    maxInternalSkewness 4;
    maxConcave          80;
    minVol              1e-13;
    minTetQuality       1e-15;
    minArea             -1;
    minTwist            0.02;
    minDeterminant      0.001;
    minFaceWeight       0.02;
    minVolRatio         0.01;
    minTriangleTwist    -1;
    nSmoothScale        4;
    errorReduction      0.75;

    relaxed
    {{
        maxNonOrtho     75;
    }}
}}

mergeTolerance 1e-6;
"""
    _write(case_dir / "system" / "snappyHexMeshDict", "dictionary", "snappyHexMeshDict", body)

    _write(
        case_dir / "system" / "surfaceFeatureExtractDict",
        "dictionary",
        "surfaceFeatureExtractDict",
        f"""\
{stl_name}
{{
    extractionMethod    extractFromSurface;
    includedAngle       150;
    subsetFeatures      {{ nonManifoldEdges no; openEdges yes; }}
    writeObj            no;
}}
""",
    )


def write_fields(case_dir: Path, spec: CaseSpec) -> None:
    """Write the ``0/`` initial and boundary conditions."""
    f = spec.flow
    u = f.u_inf_m_s
    yaw = math.radians(spec.yaw_deg)
    u_vec = (u * math.cos(yaw), -u * math.sin(yaw), 0.0)

    side_name = "symmetry" if spec.domain.half_model else "sideMin"
    side_bc = "symmetryPlane" if spec.domain.half_model else "slip"

    if spec.ground == "moving":
        # Ground translating with the freestream: reproduces road motion and is
        # mandatory for a real vehicle. Wrong for a fixed-floor wind tunnel.
        ground_u = f"""\
    ground
    {{
        type            fixedValue;
        value           uniform {_vec(u_vec)};
    }}"""
        ground_wall = "        type            zeroGradient;"
    else:
        # Stationary no-slip floor: matches a fixed-floor wind tunnel, including
        # its developing floor boundary layer.
        ground_u = """\
    ground
    {
        type            noSlip;
    }"""
        ground_wall = "        type            zeroGradient;"

    _write(
        case_dir / "0" / "U",
        "volVectorField",
        "U",
        f"""\
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform {_vec(u_vec)};

boundaryField
{{
    inlet
    {{
        type            fixedValue;
        value           uniform {_vec(u_vec)};
    }}
    outlet
    {{
        type            inletOutlet;
        inletValue      uniform (0 0 0);
        value           uniform {_vec(u_vec)};
    }}
{ground_u}
    top             {{ type slip; }}
    farfield        {{ type slip; }}
    {side_name}     {{ type {side_bc}; }}
    "{spec.body_patch_name}.*"
    {{
        type            noSlip;
    }}
}}
""",
    )

    _write(
        case_dir / "0" / "p",
        "volScalarField",
        "p",
        f"""\
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;

boundaryField
{{
    inlet           {{ type zeroGradient; }}
    outlet
    {{
        type            fixedValue;
        value           uniform 0;
    }}
    ground          {{ type zeroGradient; }}
    top             {{ type slip; }}
    farfield        {{ type slip; }}
    {side_name}     {{ type {side_bc}; }}
    "{spec.body_patch_name}.*"
    {{
{ground_wall}
    }}
}}
""",
    )

    _write(
        case_dir / "0" / "k",
        "volScalarField",
        "k",
        f"""\
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform {f.k_m2_s2:.9g};

boundaryField
{{
    inlet
    {{
        type            fixedValue;
        value           uniform {f.k_m2_s2:.9g};
    }}
    outlet
    {{
        type            inletOutlet;
        inletValue      uniform {f.k_m2_s2:.9g};
        value           uniform {f.k_m2_s2:.9g};
    }}
    ground
    {{
        type            kqRWallFunction;
        value           uniform {f.k_m2_s2:.9g};
    }}
    top             {{ type slip; }}
    farfield        {{ type slip; }}
    {side_name}     {{ type {side_bc}; }}
    "{spec.body_patch_name}.*"
    {{
        type            kqRWallFunction;
        value           uniform {f.k_m2_s2:.9g};
    }}
}}
""",
    )

    _write(
        case_dir / "0" / "omega",
        "volScalarField",
        "omega",
        f"""\
dimensions      [0 0 -1 0 0 0 0];
internalField   uniform {f.omega_1_s:.9g};

boundaryField
{{
    inlet
    {{
        type            fixedValue;
        value           uniform {f.omega_1_s:.9g};
    }}
    outlet
    {{
        type            inletOutlet;
        inletValue      uniform {f.omega_1_s:.9g};
        value           uniform {f.omega_1_s:.9g};
    }}
    ground
    {{
        type            omegaWallFunction;
        value           uniform {f.omega_1_s:.9g};
    }}
    top             {{ type slip; }}
    farfield        {{ type slip; }}
    {side_name}     {{ type {side_bc}; }}
    "{spec.body_patch_name}.*"
    {{
        type            omegaWallFunction;
        value           uniform {f.omega_1_s:.9g};
    }}
}}
""",
    )

    _write(
        case_dir / "0" / "nut",
        "volScalarField",
        "nut",
        f"""\
dimensions      [0 2 -1 0 0 0 0];
internalField   uniform 0;

boundaryField
{{
    inlet           {{ type calculated; value uniform 0; }}
    outlet          {{ type calculated; value uniform 0; }}
    ground
    {{
        type            nutkWallFunction;
        value           uniform 0;
    }}
    top             {{ type slip; }}
    farfield        {{ type slip; }}
    {side_name}     {{ type {side_bc}; }}
    "{spec.body_patch_name}.*"
    {{
        type            nutkWallFunction;
        value           uniform 0;
    }}
}}
""",
    )


def write_constant(case_dir: Path, spec: CaseSpec) -> None:
    """Write transport and turbulence properties."""
    _write(
        case_dir / "constant" / "transportProperties",
        "dictionary",
        "transportProperties",
        f"transportModel  Newtonian;\n\nnu              {spec.flow.nu_m2_s:.9g};\n",
    )
    _write(
        case_dir / "constant" / "turbulenceProperties",
        "dictionary",
        "turbulenceProperties",
        """\
simulationType  RAS;

RAS
{
    RASModel        kOmegaSST;
    turbulence      on;
    printCoeffs     on;
}
""",
    )


def write_system(case_dir: Path, spec: CaseSpec) -> None:
    """Write controlDict, fvSchemes, fvSolution, decomposeParDict, functionObjects."""
    s = spec.solver
    fc = spec.forces

    if spec.transient is not None:
        t = spec.transient
        time_controls = f"""\
application     pimpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {t.end_time_s:.9g};
deltaT          {t.initial_delta_t_s:.9g};
writeControl    adjustableRunTime;
writeInterval   {t.write_interval_s:.9g};
adjustTimeStep  yes;
maxCo           {t.max_courant:.9g};
maxDeltaT       {t.write_interval_s / 10.0:.9g};
purgeWrite      2;"""
    else:
        time_controls = f"""\
application     simpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {s.end_iteration};
deltaT          1;
writeControl    timeStep;
writeInterval   {s.write_interval};
purgeWrite      2;"""

    _write(
        case_dir / "system" / "controlDict",
        "dictionary",
        "controlDict",
        f"""\
{time_controls}
writeFormat     binary;
writePrecision  8;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable false;

functions
{{
    solverInfo
    {{
        type            solverInfo;
        libs            (utilityFunctionObjects);
        fields          (U p k omega);
        writeResidualFields no;
        writeControl    timeStep;
        writeInterval   1;
    }}

    forceCoeffs
    {{
        type            forceCoeffs;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   1;
        log             no;

        patches         ("{spec.body_patch_name}.*");
        rho             rhoInf;
        rhoInf          1;
        magUInf         {spec.flow.u_inf_m_s:.9g};
        lRef            {fc.l_ref_m:.9g};
        Aref            {fc.a_ref_m2:.9g};
        liftDir         (0 0 1);
        dragDir         (1 0 0);
        pitchAxis       (0 1 0);
        CofR            {_vec(fc.cofr)};
    }}

    yPlus
    {{
        type            yPlus;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
        log             no;
    }}
}}
""",
    )

    if spec.transient is not None:
        # Second-order implicit in time. Convection is unbounded linearUpwindV
        # rather than the "bounded" variant, which exists to compensate for the
        # missing time term in a steady run and is wrong once ddt is present.
        ddt_block = """\
ddtSchemes
{
    default         backward;
}"""
        div_block = """\
divSchemes
{
    default         none;
    div(phi,U)      Gauss linearUpwindV grad(U);
    turbulence      Gauss limitedLinear 1;
    div(phi,k)      $turbulence;
    div(phi,omega)  $turbulence;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}"""
    else:
        ddt_block = """\
ddtSchemes
{
    default         steadyState;
}"""
        div_block = """\
divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwindV grad(U);
    turbulence      bounded Gauss upwind;
    div(phi,k)      $turbulence;
    div(phi,omega)  $turbulence;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}"""

    _write(
        case_dir / "system" / "fvSchemes",
        "dictionary",
        "fvSchemes",
        f"""\
{ddt_block}

gradSchemes
{{
    default         Gauss linear;
    grad(U)         cellLimited Gauss linear 1;
}}

{div_block}

laplacianSchemes
{{
    default         Gauss linear corrected;
}}

interpolationSchemes
{{
    default         linear;
}}

snGradSchemes
{{
    default         corrected;
}}

wallDist
{{
    method          meshWave;
}}
""",
    )

    if spec.transient is not None:
        t = spec.transient
        relax = "\n".join(f"        {k}    {v};" for k, v in t.relaxation.items())
        # PIMPLE needs "*Final" entries: the last outer corrector of each
        # timestep is solved to a tight tolerance, the earlier ones are not.
        solvers_block = """\
    p
    {
        solver          GAMG;
        tolerance       1e-7;
        relTol          0.01;
        smoother        GaussSeidel;
    }

    pFinal
    {
        $p;
        relTol          0;
    }

    Phi
    {
        $p;
        relTol          0.01;
    }

    "(U|k|omega)"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-8;
        relTol          0.1;
        nSweeps         1;
    }

    "(U|k|omega)Final"
    {
        $U;
        relTol          0;
    }"""
        algorithm_block = f"""\
PIMPLE
{{
    nOuterCorrectors            {t.n_outer_correctors};
    nCorrectors                 {t.n_correctors};
    nNonOrthogonalCorrectors    {t.n_non_orthogonal_correctors};
    // Courant numbers above 1 are only stable because the outer correctors
    // re-solve the momentum-pressure coupling within each timestep.
    turbOnFinalIterOnly         no;
}}"""
        relax_block = f"""\
relaxationFactors
{{
    fields
    {{
        p       {t.relaxation.get('p', 0.3)};
    }}
    equations
    {{
{relax}
    }}
}}"""
    else:
        relax = "\n".join(f"        {k}    {v};" for k, v in s.relaxation.items())
        resid = "\n".join(f"        {k}    {v:g};" for k, v in s.residual_control.items())
        solvers_block = """\
    p
    {
        solver          GAMG;
        tolerance       1e-7;
        relTol          0.01;
        smoother        GaussSeidel;
    }

    Phi
    {
        $p;
        relTol          0.01;
    }

    "(U|k|omega)"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-8;
        relTol          0.1;
        nSweeps         1;
    }"""
        algorithm_block = f"""\
SIMPLE
{{
    nNonOrthogonalCorrectors {s.n_non_orthogonal_correctors};
    consistent      {"yes" if s.consistent else "no"};

    residualControl
    {{
{resid}
    }}
}}"""
        relax_block = f"""\
relaxationFactors
{{
    fields
    {{
        p       {s.relaxation.get('p', 0.3)};
    }}
    equations
    {{
{relax}
    }}
}}"""

    _write(
        case_dir / "system" / "fvSolution",
        "dictionary",
        "fvSolution",
        f"""\
solvers
{{
{solvers_block}
}}

{algorithm_block}

potentialFlow
{{
    nNonOrthogonalCorrectors 10;
}}

{relax_block}

cache
{{
    grad(U);
}}
""",
    )

    _write(
        case_dir / "system" / "decomposeParDict",
        "dictionary",
        "decomposeParDict",
        f"numberOfSubdomains {spec.n_processors};\n\nmethod          hierarchical;\n\n"
        f"coeffs\n{{\n    n   ({spec.n_processors} 1 1);\n}}\n",
    )

    _write(
        case_dir / "system" / "meshQualityDict",
        "dictionary",
        "meshQualityDict",
        '#includeEtc "caseDicts/meshQualityDict"\n',
    )


def write_case(case_dir: Path, spec: CaseSpec, overwrite: bool = False) -> Path:
    """Write a complete, runnable OpenFOAM case directory.

    Args:
        case_dir: Destination directory.
        spec: Full case specification.
        overwrite: If True, an existing directory is removed first.

    Returns:
        The case directory.

    Raises:
        ConfigError: If the directory exists and ``overwrite`` is False, or if
            the STL referenced by ``spec`` is missing.
    """
    case_dir = Path(case_dir)
    if case_dir.exists():
        if not overwrite:
            raise ConfigError(
                f"case directory {case_dir} already exists; pass overwrite=True "
                "to replace it (refusing to silently merge into a stale case)"
            )
        shutil.rmtree(case_dir)

    if not spec.stl_path.is_file():
        raise ConfigError(f"STL not found: {spec.stl_path}")

    case_dir.mkdir(parents=True)
    tri = case_dir / "constant" / "triSurface"
    tri.mkdir(parents=True)
    shutil.copy2(spec.stl_path, tri / spec.stl_path.name)

    write_block_mesh(case_dir, spec)
    write_snappy(case_dir, spec)
    write_fields(case_dir, spec)
    write_constant(case_dir, spec)
    write_system(case_dir, spec)

    log.info(
        "case written",
        extra={
            "case": spec.name,
            "case_dir": str(case_dir),
            "reynolds": spec.flow.reynolds(spec.body_length_m),
            "ground": spec.ground,
            "yaw_deg": spec.yaw_deg,
            "a_ref_m2": spec.forces.a_ref_m2,
            "symmetry_factor": spec.forces.symmetry_factor,
        },
    )
    return case_dir


def spec_fingerprint(spec: CaseSpec) -> dict[str, object]:
    """Return a JSON-serialisable dict of the spec, for hashing into provenance."""
    data = asdict(spec)
    data["stl_path"] = str(spec.stl_path.name)
    return data
