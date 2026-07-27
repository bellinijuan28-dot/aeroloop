"""OpenFOAM case generation."""

from __future__ import annotations

from pathlib import Path

import pytest

from aeroloop.cfd.case import (
    CaseSpec,
    Domain,
    FlowConditions,
    ForceCoeffSpec,
    MeshSpec,
    background_grid,
    location_in_mesh,
    write_case,
)
from aeroloop.cfd.runner import n_background_cells, read_boundary_patches
from aeroloop.errors import ConfigError
from aeroloop.geom.ahmed import AhmedGeometry, write_stl


@pytest.fixture()
def spec(tmp_path: Path) -> CaseSpec:
    geom = AhmedGeometry(slant_angle_deg=25.0)
    stl = tmp_path / "ahmed.stl"
    mesh = write_stl(geom, str(stl))
    return CaseSpec(
        name="t", stl_path=stl, body_patch_name="ahmed",
        body_length_m=geom.length_m,
        body_bounds=tuple(map(tuple, mesh.bounds)),  # type: ignore[arg-type]
        flow=FlowConditions(u_inf_m_s=40.0),
        mesh=MeshSpec(base_cell_m=0.1),
        forces=ForceCoeffSpec(
            a_ref_m2=geom.reference_area_m2, l_ref_m=geom.length_m,
            cofr=(0.0, 0.0, 0.0), patches=("ahmed",), symmetry_factor=2.0,
        ),
        domain=Domain(),
    )


def test_keep_point_sits_at_a_cell_centre_not_a_face(spec: CaseSpec) -> None:
    """A keep-point on a background cell face makes snappyHexMesh abort."""
    lo, _, counts, cell = background_grid(spec)
    point = location_in_mesh(spec)
    for axis in range(3):
        offset = (point[axis] - lo[axis]) / cell[axis]
        # Exactly half-way between two integers => a cell centre.
        assert offset % 1.0 == pytest.approx(0.5, abs=1e-9)
        assert 0.0 < offset < counts[axis]


def test_keep_point_is_upstream_of_the_body(spec: CaseSpec) -> None:
    assert location_in_mesh(spec)[0] < spec.body_bounds[0][0]


def test_turbulence_inlet_values(spec: CaseSpec) -> None:
    flow = spec.flow
    assert flow.k_m2_s2 == pytest.approx(1.5 * (40.0 * 0.002) ** 2)
    assert flow.reynolds(1.044) == pytest.approx(40.0 * 1.044 / 1.5e-5)


def test_case_is_written_with_every_required_dictionary(spec: CaseSpec, tmp_path: Path) -> None:
    case_dir = write_case(tmp_path / "case", spec)
    for relative in (
        "system/blockMeshDict", "system/snappyHexMeshDict", "system/controlDict",
        "system/fvSchemes", "system/fvSolution", "system/decomposeParDict",
        "system/surfaceFeatureExtractDict",
        "constant/transportProperties", "constant/turbulenceProperties",
        "0/U", "0/p", "0/k", "0/omega", "0/nut",
        "constant/triSurface/ahmed.stl",
    ):
        assert (case_dir / relative).is_file(), relative


def test_reference_values_reach_the_force_dictionary(spec: CaseSpec, tmp_path: Path) -> None:
    case_dir = write_case(tmp_path / "case", spec)
    control = (case_dir / "system" / "controlDict").read_text()
    assert "Aref            0.112" in control
    assert "lRef            1.044" in control
    assert "magUInf         40" in control


def test_stationary_and_moving_ground_differ(spec: CaseSpec, tmp_path: Path) -> None:
    from dataclasses import replace

    stationary = write_case(tmp_path / "a", replace(spec, ground="stationary"))
    moving = write_case(tmp_path / "b", replace(spec, ground="moving"))
    assert "noSlip" in (stationary / "0" / "U").read_text()
    moving_u = (moving / "0" / "U").read_text()
    assert "fixedValue" in moving_u and "40 " in moving_u


def test_existing_case_is_not_silently_overwritten(spec: CaseSpec, tmp_path: Path) -> None:
    write_case(tmp_path / "case", spec)
    with pytest.raises(ConfigError, match="already exists"):
        write_case(tmp_path / "case", spec)


def test_missing_stl_raises(spec: CaseSpec, tmp_path: Path) -> None:
    from dataclasses import replace

    bad = replace(spec, stl_path=tmp_path / "nope.stl")
    with pytest.raises(ConfigError, match="STL not found"):
        write_case(tmp_path / "case2", bad)


def test_yaw_requires_a_full_model(spec: CaseSpec) -> None:
    from dataclasses import replace

    with pytest.raises(ConfigError, match="half model"):
        replace(spec, yaw_deg=5.0)


def test_background_cell_count_matches_the_dict(spec: CaseSpec, tmp_path: Path) -> None:
    case_dir = write_case(tmp_path / "case", spec)
    _, _, counts, _ = background_grid(spec)
    block = (case_dir / "system" / "blockMeshDict").read_text()
    assert f"({counts[0]} {counts[1]} {counts[2]})" in block
    assert n_background_cells(spec) == counts[0] * counts[1] * counts[2]


def test_boundary_patch_parser_ignores_the_header(tmp_path: Path) -> None:
    poly = tmp_path / "constant" / "polyMesh"
    poly.mkdir(parents=True)
    (poly / "boundary").write_text(
        "FoamFile\n{\n    version 2.0;\n}\n"
        "// * * * * * //\n\n7\n(\n"
        "    inlet\n    {\n        type patch;\n    }\n"
        "    ahmed\n    {\n        type wall;\n    }\n)\n"
    )
    patches = read_boundary_patches(tmp_path)
    assert "FoamFile" not in patches
    assert set(patches) == {"inlet", "ahmed"}
