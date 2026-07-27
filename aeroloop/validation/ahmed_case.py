"""Ahmed-body validation case construction.

Builds the CaseSpec used by the Phase-0 gate. The mesh refinement study varies
*only* the background cell size, keeping every snappyHexMesh refinement level
fixed, so that all cell sizes scale by a single constant ratio. Richardson
extrapolation assumes exactly that kind of systematic refinement; changing
refinement levels between grids invalidates the observed order of convergence.

Ground boundary condition
-------------------------
These cases use a **stationary** no-slip floor, not the moving ground used for
vehicle cases. The Ahmed body was measured in a fixed-floor wind tunnel with a
developing floor boundary layer, and the published drag coefficients include
that effect. Validating a moving-ground setup against fixed-floor data would
compare two different flows.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from aeroloop.cfd.case import (
    CaseSpec,
    Domain,
    FlowConditions,
    ForceCoeffSpec,
    MeshSpec,
    RefinementBox,
    SolverSpec,
)
from aeroloop.geom.ahmed import AhmedGeometry, write_stl

#: Freestream speed of ERCOFTAC AC1-05 EXP-2 (Lienhart & Becker) and of
#: Meile et al. (2011): 40 m/s, giving Re_L = 2.78e6 with air at 20 C.
AHMED_U_INF_M_S: float = 40.0


@dataclass(frozen=True)
class AhmedMeshLevel:
    """One grid in the refinement study."""

    name: str
    base_cell_m: float


#: Systematic refinement with a constant ratio r = sqrt(2) ~ 1.414 between
#: successive grids, which is above the r >= 1.3 recommended by ASME V&V 20.
#:
#: Four levels are defined rather than three. The grid-convergence study uses
#: the three finest grids that actually reached a converged steady state; on
#: this geometry the finest grid resolves enough wake unsteadiness that the
#: steady solver stops converging, and a study built on a non-converged solution
#: would be measuring iterative error, not discretisation error.
DEFAULT_LEVELS: tuple[AhmedMeshLevel, ...] = (
    AhmedMeshLevel("vcoarse", 0.226),
    AhmedMeshLevel("coarse", 0.160),
    AhmedMeshLevel("medium", 0.113),
    AhmedMeshLevel("fine", 0.080),
)


def wake_boxes(geom: AhmedGeometry) -> tuple[RefinementBox, ...]:
    """Refinement regions: near-body shell, wake, and underbody channel."""
    length = geom.length_m
    half_w = geom.width_m / 2.0
    return (
        RefinementBox(
            name="nearBody",
            min_corner=(-0.25 * length, -1.6 * half_w, 0.0),
            max_corner=(1.6 * length, 1.6 * half_w, geom.z_top_m + 0.35 * geom.height_m),
            level=2,
        ),
        RefinementBox(
            name="wake",
            min_corner=(length - 0.15, -1.3 * half_w, 0.0),
            max_corner=(length + 2.0 * length, 1.3 * half_w, geom.z_top_m + 0.15),
            level=3,
        ),
        RefinementBox(
            name="underbody",
            min_corner=(-0.1, -1.2 * half_w, 0.0),
            max_corner=(length + 0.5, 1.2 * half_w, geom.z_bottom_m + 0.02),
            level=3,
        ),
    )


def build_spec(
    slant_angle_deg: float,
    level: AhmedMeshLevel,
    stl_dir: Path,
    n_processors: int = 4,
    end_iteration: int = 2000,
    domain: Domain | None = None,
    surface_levels: tuple[int, int] = (3, 4),
    n_layers: int = 3,
) -> tuple[CaseSpec, AhmedGeometry]:
    """Build the CaseSpec and geometry for one Ahmed validation run."""
    geom = AhmedGeometry(slant_angle_deg=slant_angle_deg)
    stl_dir.mkdir(parents=True, exist_ok=True)
    stl_path = stl_dir / f"ahmed_{slant_angle_deg:g}deg.stl"
    mesh_obj = write_stl(geom, str(stl_path))

    spec = CaseSpec(
        name=f"ahmed_{slant_angle_deg:g}deg_{level.name}",
        stl_path=stl_path,
        body_patch_name="ahmed",
        body_length_m=geom.length_m,
        body_bounds=tuple(map(tuple, mesh_obj.bounds)),  # type: ignore[arg-type]
        flow=FlowConditions(
            u_inf_m_s=AHMED_U_INF_M_S,
            nu_m2_s=1.5e-5,
            rho_kg_m3=1.205,
            turbulence_intensity=0.002,
            turbulence_length_scale_m=0.01,
        ),
        mesh=MeshSpec(
            base_cell_m=level.base_cell_m,
            surface_level_min=surface_levels[0],
            surface_level_max=surface_levels[1],
            n_layers=n_layers,
            refinement_boxes=wake_boxes(geom),
        ),
        forces=ForceCoeffSpec(
            a_ref_m2=geom.reference_area_m2,
            l_ref_m=geom.length_m,
            cofr=(0.0, 0.0, 0.0),
            patches=("ahmed",),
            # Half model: forces are integrated over half the body while Aref is
            # the full frontal area, so coefficients are doubled.
            symmetry_factor=2.0,
        ),
        # Reduced from the vehicle-case farfield to keep the validation
        # affordable. Blockage ratio is ~0.8%, low enough that no blockage
        # correction is applied; the report states the value.
        domain=domain
        or Domain(
            upstream_lengths=2.0,
            downstream_lengths=5.0,
            side_lengths=2.5,
            top_lengths=2.5,
            half_model=True,
        ),
        solver=SolverSpec(
            end_iteration=end_iteration,
            write_interval=max(500, end_iteration // 2),
            n_processors=n_processors,
            potential_flow_init=True,
        ),
        ground="stationary",
        yaw_deg=0.0,
    )
    return spec, geom


def blockage_ratio(spec: CaseSpec, geom: AhmedGeometry) -> float:
    """Frontal-area blockage of the body in its domain cross-section."""
    from aeroloop.cfd.case import background_grid

    lo, hi, _, _ = background_grid(spec)
    cross_section = (hi[1] - lo[1]) * (hi[2] - lo[2])
    frontal = geom.reference_area_m2 / (2.0 if spec.domain.half_model else 1.0)
    return frontal / cross_section
