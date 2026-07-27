"""Parametric Ahmed reference body.

Geometry per Ahmed, Ramm & Faltin (1984), SAE 840300. All dimensions in metres;
the source paper specifies them in millimetres and they are converted here once,
explicitly, so no magic numbers appear downstream.

Construction
------------
The body is the boolean intersection of two extruded profiles:

* the **side profile** (x-z plane), extruded across the full width, which carries
  the front rounding in side view and the rear slant;
* the **plan profile** (x-y plane), extruded across the full height, which
  carries the front rounding in plan view.

This reproduces the two independent R=100 mm roundings that the source drawing
specifies in side view and plan view. The blend where they meet is the
intersection of two cylindrical roundings rather than a true spherical corner
patch. That is the standard simplification used in the ERCOFTAC AC1-05 test-case
meshes; it is documented here because it is a real (small) geometric deviation
and the validation report must not pretend the geometry is exact.

Coordinate system (aeroloop vehicle convention)
-----------------------------------------------
* ``+X`` points rearward (downstream); the nose is at ``x = 0``.
* ``+Y`` is lateral; the symmetry plane is ``y = 0``.
* ``+Z`` is up; the ground plane is ``z = 0``.

Freestream therefore flows in ``+X`` and drag is the ``+X`` force component.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Final

import numpy as np
import trimesh
from shapely.geometry import Polygon

from aeroloop.errors import GeometryError

# --- Ahmed, Ramm & Faltin (1984) SAE 840300, Fig. 1 ------------------------
# Source dimensions are in millimetres; converted to metres exactly once here.
LENGTH_M: Final[float] = 1.044
WIDTH_M: Final[float] = 0.389
HEIGHT_M: Final[float] = 0.288
GROUND_CLEARANCE_M: Final[float] = 0.050
FRONT_RADIUS_M: Final[float] = 0.100
SLANT_LENGTH_M: Final[float] = 0.222
STILT_DIAMETER_M: Final[float] = 0.030

#: Reference frontal area used for all Ahmed-body force coefficients.
#: Equals WIDTH_M * HEIGHT_M = 0.112032 m^2; the literature rounds this to
#: 0.112 m^2 and every published Cd is normalised by the rounded value.
REFERENCE_AREA_M2: Final[float] = 0.112


@dataclass(frozen=True)
class AhmedGeometry:
    """Parameters of one Ahmed body configuration.

    Attributes:
        slant_angle_deg: Rear slant angle in degrees, measured from horizontal.
        include_stilts: Whether to model the four cylindrical support stilts.
            The wind-tunnel model is supported on stilts and the published
            drag coefficients include their interference drag. Omitting them is
            common practice and shifts Cd by roughly 0.005-0.010; when False,
            that bias is recorded in the validation report rather than hidden.
        arc_segments: Number of straight segments used to discretise each
            90-degree front rounding arc.
    """

    slant_angle_deg: float
    include_stilts: bool = False
    arc_segments: int = 48
    length_m: float = LENGTH_M
    width_m: float = WIDTH_M
    height_m: float = HEIGHT_M
    ground_clearance_m: float = GROUND_CLEARANCE_M
    front_radius_m: float = FRONT_RADIUS_M
    slant_length_m: float = SLANT_LENGTH_M
    stilt_diameter_m: float = STILT_DIAMETER_M
    metadata: dict[str, float | bool | str] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.slant_angle_deg < 90.0:
            raise GeometryError(
                f"slant_angle_deg must be in [0, 90), got {self.slant_angle_deg}"
            )
        if self.slant_drop_m >= self.height_m:
            raise GeometryError(
                f"slant angle {self.slant_angle_deg} deg drops "
                f"{self.slant_drop_m:.4f} m over a {self.height_m:.4f} m tall body: "
                "the slant would consume the entire rear face"
            )
        if self.front_radius_m > min(self.height_m, self.width_m) / 2.0:
            raise GeometryError(
                f"front_radius_m {self.front_radius_m} exceeds half the body "
                f"height/width; the rounding would self-intersect"
            )

    @property
    def slant_drop_m(self) -> float:
        """Vertical drop of the slanted face."""
        return self.slant_length_m * math.sin(math.radians(self.slant_angle_deg))

    @property
    def slant_run_m(self) -> float:
        """Streamwise (x) extent of the slanted face."""
        return self.slant_length_m * math.cos(math.radians(self.slant_angle_deg))

    @property
    def base_height_m(self) -> float:
        """Height of the vertical rear base below the slant."""
        return self.height_m - self.slant_drop_m

    @property
    def reference_area_m2(self) -> float:
        """Frontal area used to normalise force coefficients."""
        return REFERENCE_AREA_M2

    @property
    def z_bottom_m(self) -> float:
        return self.ground_clearance_m

    @property
    def z_top_m(self) -> float:
        return self.ground_clearance_m + self.height_m


def _arc(
    cx: float, cy: float, radius: float, start_deg: float, end_deg: float, segments: int
) -> list[tuple[float, float]]:
    """Sample a circular arc, inclusive of both endpoints."""
    angles = np.linspace(math.radians(start_deg), math.radians(end_deg), segments + 1)
    return [(cx + radius * math.cos(a), cy + radius * math.sin(a)) for a in angles]


def _dedupe(points: list[tuple[float, float]], tol: float = 1e-12) -> list[tuple[float, float]]:
    """Drop consecutive coincident points (including the wrap-around pair).

    Arc sampling reproduces the vertex that ends the preceding straight segment.
    Left in place, those duplicates extrude into zero-area faces and the result
    is not watertight, so they are removed before the polygon is built.
    """
    out: list[tuple[float, float]] = []
    for point in points:
        if out and abs(point[0] - out[-1][0]) < tol and abs(point[1] - out[-1][1]) < tol:
            continue
        out.append(point)
    while len(out) > 1 and abs(out[0][0] - out[-1][0]) < tol and abs(out[0][1] - out[-1][1]) < tol:
        out.pop()
    return out


def _side_profile(geom: AhmedGeometry) -> Polygon:
    """Side-view (x, z) outline: rounded nose, flat underside, rear slant."""
    r = geom.front_radius_m
    z0, z1 = geom.z_bottom_m, geom.z_top_m
    x1 = geom.length_m

    points: list[tuple[float, float]] = []
    # Underside, nose-to-tail.
    points.append((r, z0))
    points.append((x1, z0))
    # Vertical rear base.
    points.append((x1, z0 + geom.base_height_m))
    # Slant, running forward and upward to the roof.
    points.append((x1 - geom.slant_run_m, z1))
    # Roof, tail-to-nose.
    points.append((r, z1))
    # Front upper rounding: centre (r, z1 - r), sweeping 90deg -> 180deg.
    points += _arc(r, z1 - r, r, 90.0, 180.0, geom.arc_segments)
    # Front lower rounding: centre (r, z0 + r), sweeping 180deg -> 270deg.
    points += _arc(r, z0 + r, r, 180.0, 270.0, geom.arc_segments)

    polygon = Polygon(_dedupe(points))
    if not polygon.is_valid:
        raise GeometryError("Ahmed side profile is self-intersecting")
    return polygon


def _plan_profile(geom: AhmedGeometry) -> Polygon:
    """Plan-view (x, y) outline: rounded nose, constant width aft of the nose."""
    r = geom.front_radius_m
    half_w = geom.width_m / 2.0
    x1 = geom.length_m

    points: list[tuple[float, float]] = []
    points.append((r, -half_w))
    points.append((x1, -half_w))
    points.append((x1, half_w))
    points.append((r, half_w))
    # Left front rounding: centre (r, half_w - r), 90deg -> 180deg.
    points += _arc(r, half_w - r, r, 90.0, 180.0, geom.arc_segments)
    # Right front rounding: centre (r, -(half_w - r)), 180deg -> 270deg.
    points += _arc(r, -(half_w - r), r, 180.0, 270.0, geom.arc_segments)

    polygon = Polygon(_dedupe(points))
    if not polygon.is_valid:
        raise GeometryError("Ahmed plan profile is self-intersecting")
    return polygon


def _stilts(geom: AhmedGeometry) -> list[trimesh.Trimesh]:
    """Four cylindrical support stilts, per the wind-tunnel model."""
    radius = geom.stilt_diameter_m / 2.0
    height = geom.ground_clearance_m
    # Stilt centres per SAE 840300: 163.5 mm inboard of centreline, 202 mm and
    # 654 mm aft of the nose.
    positions = [(0.202, 0.1635), (0.202, -0.1635), (0.654, 0.1635), (0.654, -0.1635)]
    out: list[trimesh.Trimesh] = []
    for x, y in positions:
        cyl = trimesh.creation.cylinder(radius=radius, height=height, sections=24)
        cyl.apply_translation((x, y, height / 2.0))
        out.append(cyl)
    return out


def build_mesh(geom: AhmedGeometry) -> trimesh.Trimesh:
    """Build the Ahmed body as a watertight triangle mesh.

    Returns:
        A single watertight, outward-oriented :class:`trimesh.Trimesh`.

    Raises:
        GeometryError: If the boolean construction produces a mesh that is not
            watertight, not a single body, or has degenerate faces.
    """
    side = _side_profile(geom)
    plan = _plan_profile(geom)

    # Side profile lives in (x, z); extrude along the mesh's local +Z, then map
    # local (a, b, c) -> world (a, W/2 - c, b) so the extrusion becomes the
    # lateral axis. This is a proper rotation about +X (determinant +1) followed
    # by a translation: a mirror here would invert the winding and the boolean
    # engine would reject the solid as not a volume.
    side_solid = trimesh.creation.extrude_polygon(side, height=geom.width_m)
    to_world = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, geom.width_m / 2.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    side_solid.apply_transform(to_world)

    # Plan profile lives in (x, y); extrude along +Z then lift by the clearance.
    plan_solid = trimesh.creation.extrude_polygon(plan, height=geom.height_m)
    plan_solid.apply_translation((0.0, 0.0, geom.z_bottom_m))

    for name, solid in (("side", side_solid), ("plan", plan_solid)):
        if not solid.is_volume:
            raise GeometryError(
                f"Ahmed {name} extrusion is not a closed volume "
                f"(watertight={solid.is_watertight}, "
                f"winding_consistent={solid.is_winding_consistent}); "
                "the boolean intersection cannot proceed"
            )

    body = side_solid.intersection(plan_solid)
    if isinstance(body, list):  # pragma: no cover - backend dependent
        raise GeometryError("boolean intersection returned multiple bodies")

    if geom.include_stilts:
        body = trimesh.boolean.union([body, *_stilts(geom)])

    body.process(validate=True)
    body.fix_normals()
    _assert_valid(body, geom)
    return body


def _assert_valid(mesh: trimesh.Trimesh, geom: AhmedGeometry) -> None:
    """Hard-fail on any property that would make the mesh unusable for CFD."""
    if not mesh.is_watertight:
        raise GeometryError(
            f"Ahmed body at {geom.slant_angle_deg} deg is not watertight "
            f"({len(trimesh.repair.broken_faces(mesh))} broken faces)"
        )
    if mesh.body_count != 1:
        raise GeometryError(
            f"Ahmed body split into {mesh.body_count} disconnected bodies"
        )
    if not mesh.is_winding_consistent:
        raise GeometryError("Ahmed body has inconsistent face winding")
    if mesh.volume <= 0.0:
        raise GeometryError(
            f"Ahmed body has non-positive volume {mesh.volume:.6e} m^3; "
            "normals point inward"
        )
    degenerate = int((mesh.area_faces <= 0.0).sum())
    if degenerate:
        raise GeometryError(f"Ahmed body has {degenerate} degenerate faces")

    # Independent dimensional check against the source drawing.
    lo, hi = mesh.bounds
    expected = {
        "length_x": (geom.length_m, hi[0] - lo[0]),
        "width_y": (geom.width_m, hi[1] - lo[1]),
        "height_z": (geom.height_m, hi[2] - lo[2]),
        "nose_x": (0.0, lo[0]),
        "underbody_z": (geom.z_bottom_m, lo[2]),
    }
    for name, (want, got) in expected.items():
        if abs(want - got) > 1e-6:
            raise GeometryError(
                f"Ahmed body dimension {name}: expected {want:.6f} m, got {got:.6f} m"
            )


def write_stl(geom: AhmedGeometry, path: str) -> trimesh.Trimesh:
    """Build the body and write it to ``path`` as binary STL."""
    mesh = build_mesh(geom)
    mesh.export(path)
    return mesh
