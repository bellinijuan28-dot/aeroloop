"""Geometric correctness of the Ahmed reference body."""

from __future__ import annotations

import math

import pytest

from aeroloop.errors import GeometryError
from aeroloop.geom.ahmed import AhmedGeometry, build_mesh


@pytest.mark.parametrize("angle", [0.0, 25.0, 35.0])
def test_mesh_is_watertight_single_solid(angle: float) -> None:
    mesh = build_mesh(AhmedGeometry(slant_angle_deg=angle))
    assert mesh.is_watertight
    assert mesh.body_count == 1
    assert mesh.is_winding_consistent
    assert mesh.volume > 0.0
    assert int((mesh.area_faces <= 0.0).sum()) == 0


@pytest.mark.parametrize("angle", [0.0, 25.0, 35.0])
def test_dimensions_match_the_source_drawing(angle: float) -> None:
    geom = AhmedGeometry(slant_angle_deg=angle)
    mesh = build_mesh(geom)
    lo, hi = mesh.bounds
    assert hi[0] - lo[0] == pytest.approx(1.044, abs=1e-6)
    assert hi[1] - lo[1] == pytest.approx(0.389, abs=1e-6)
    assert hi[2] - lo[2] == pytest.approx(0.288, abs=1e-6)
    # Nose at the origin, underbody at the ground clearance.
    assert lo[0] == pytest.approx(0.0, abs=1e-6)
    assert lo[2] == pytest.approx(0.050, abs=1e-6)


def test_reference_area_matches_the_literature_value() -> None:
    assert AhmedGeometry(slant_angle_deg=25.0).reference_area_m2 == 0.112


@pytest.mark.parametrize(
    "angle,expected_drop",
    [(25.0, 0.222 * math.sin(math.radians(25.0))),
     (35.0, 0.222 * math.sin(math.radians(35.0)))],
)
def test_slant_geometry(angle: float, expected_drop: float) -> None:
    geom = AhmedGeometry(slant_angle_deg=angle)
    assert geom.slant_drop_m == pytest.approx(expected_drop)
    assert geom.base_height_m == pytest.approx(0.288 - expected_drop)


def test_volume_decreases_with_slant_angle() -> None:
    """A steeper slant removes more material, so volume must fall."""
    volumes = [build_mesh(AhmedGeometry(slant_angle_deg=a)).volume for a in (0.0, 25.0, 35.0)]
    assert volumes[0] > volumes[1] > volumes[2]


@pytest.mark.parametrize("angle", [-1.0, 90.0, 120.0])
def test_invalid_slant_angle_raises(angle: float) -> None:
    with pytest.raises(GeometryError):
        AhmedGeometry(slant_angle_deg=angle)


def test_slant_consuming_the_whole_rear_face_raises() -> None:
    with pytest.raises(GeometryError, match="consume the entire rear face"):
        AhmedGeometry(slant_angle_deg=85.0, slant_length_m=0.5)


def test_oversized_front_radius_raises() -> None:
    with pytest.raises(GeometryError, match="self-intersect"):
        AhmedGeometry(slant_angle_deg=25.0, front_radius_m=0.5)
