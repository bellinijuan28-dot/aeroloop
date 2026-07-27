"""Richardson extrapolation and Grid Convergence Index.

Implements the procedure of ASME V&V 20-2009 / Celik et al. (2008),
"Procedure for Estimation and Reporting of Uncertainty Due to Discretization in
CFD Applications", J. Fluids Eng. 130(7). Notation follows that paper:

* Grids are ordered 1 = finest, 2 = medium, 3 = coarsest.
* ``h`` is the representative cell size, ``(V_total / N_cells)**(1/3)`` in 3D.
* ``r21 = h2/h1``, ``r32 = h3/h2``; both should be >= 1.3.

The apparent order ``p`` is *observed*, not assumed. When it comes out far from
the formal order of the scheme, the discretisation is not in the asymptotic
range and the resulting uncertainty band is reported as unreliable rather than
quietly used as if it were.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Literal

from aeroloop.errors import ConfigError


class ConvergenceKind(str, Enum):
    """Classification from the convergence ratio ``R = eps21 / eps32``."""

    MONOTONIC = "monotonic"
    OSCILLATORY = "oscillatory"
    DIVERGENT = "divergent"
    DEGENERATE = "degenerate"


@dataclass(frozen=True)
class Grid:
    """One grid in a refinement study.

    Attributes:
        name: Label, e.g. ``"fine"``.
        n_cells: Number of cells.
        domain_volume_m3: Total fluid volume of the domain, used to form the
            representative cell size.
        value: The solution quantity of interest on this grid (e.g. Cd).
    """

    name: str
    n_cells: int
    domain_volume_m3: float
    value: float

    @property
    def h(self) -> float:
        """Representative cell size, metres."""
        if self.n_cells <= 0:
            raise ConfigError(f"grid {self.name!r} has {self.n_cells} cells")
        if self.domain_volume_m3 <= 0.0:
            raise ConfigError(f"grid {self.name!r} has non-positive domain volume")
        return float((self.domain_volume_m3 / self.n_cells) ** (1.0 / 3.0))


@dataclass(frozen=True)
class GciResult:
    """Outcome of a three-grid convergence study."""

    kind: ConvergenceKind
    apparent_order: float
    extrapolated_value: float
    gci_fine_percent: float
    gci_medium_percent: float
    approx_error_percent: float
    extrap_error_percent: float
    r21: float
    r32: float
    ratio_R: float
    h: tuple[float, float, float]
    values: tuple[float, float, float]
    asymptotic_ratio: float
    notes: tuple[str, ...] = ()

    @property
    def in_asymptotic_range(self) -> bool:
        """True when the GCI ratio is close to 1, indicating asymptotic behaviour."""
        return abs(self.asymptotic_ratio - 1.0) <= 0.10

    @property
    def reliable(self) -> bool:
        """Whether the uncertainty estimate should be trusted at face value."""
        return self.kind is ConvergenceKind.MONOTONIC and self.in_asymptotic_range

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "apparent_order": self.apparent_order,
            "extrapolated_value": self.extrapolated_value,
            "gci_fine_percent": self.gci_fine_percent,
            "gci_medium_percent": self.gci_medium_percent,
            "approx_error_percent": self.approx_error_percent,
            "extrap_error_percent": self.extrap_error_percent,
            "r21": self.r21,
            "r32": self.r32,
            "ratio_R": self.ratio_R,
            "asymptotic_ratio": self.asymptotic_ratio,
            "in_asymptotic_range": self.in_asymptotic_range,
            "reliable": self.reliable,
            "notes": list(self.notes),
        }


def _solve_apparent_order(
    eps21: float, eps32: float, r21: float, r32: float, tol: float = 1e-10, max_iter: int = 500
) -> tuple[float, tuple[str, ...]]:
    """Fixed-point solve for the apparent order p (Celik et al., eq. 3).

    ``p = |ln|eps32/eps21| + q(p)| / ln(r21)`` with
    ``q(p) = ln((r21**p - s)/(r32**p - s))`` and ``s = sign(eps32/eps21)``.

    For a constant refinement ratio ``q`` vanishes and the solve is exact in one
    step; the iteration matters when ``r21 != r32``.
    """
    notes: list[str] = []
    s = math.copysign(1.0, eps32 / eps21)
    ratio = abs(eps32 / eps21)

    p = abs(math.log(ratio)) / math.log(r21)
    for _ in range(max_iter):
        try:
            q = math.log((r21**p - s) / (r32**p - s))
        except (ValueError, ZeroDivisionError):
            notes.append("q(p) undefined during the order solve; used q = 0")
            q = 0.0
        p_new = abs(math.log(ratio) + q) / math.log(r21)
        if not math.isfinite(p_new):
            notes.append("apparent-order iteration diverged; used the q = 0 estimate")
            p_new = abs(math.log(ratio)) / math.log(r21)
            return p_new, tuple(notes)
        if abs(p_new - p) < tol:
            return p_new, tuple(notes)
        p = p_new
    notes.append(f"apparent-order iteration did not converge in {max_iter} steps")
    return p, tuple(notes)


def grid_convergence(
    fine: Grid,
    medium: Grid,
    coarse: Grid,
    safety_factor: float = 1.25,
    clamp_order: tuple[float, float] | None = (0.5, 4.0),
) -> GciResult:
    """Run a three-grid convergence study.

    Args:
        fine, medium, coarse: The three solutions, finest first.
        safety_factor: GCI factor of safety. 1.25 is the value recommended for
            three-grid studies.
        clamp_order: If set, the apparent order used for the GCI is clamped to
            this range. An unclamped order from noisy data can be absurdly large
            or near zero and produces a meaningless uncertainty band. The
            unclamped value is always reported in ``apparent_order``.

    Returns:
        A :class:`GciResult`. Check ``kind`` and ``reliable`` before using the
        numbers.

    Raises:
        ConfigError: If the grids are not ordered finest-to-coarsest or the
            refinement ratios are not greater than 1.
    """
    h1, h2, h3 = fine.h, medium.h, coarse.h
    if not (h1 < h2 < h3):
        raise ConfigError(
            "grids must be ordered finest to coarsest: got representative sizes "
            f"h1={h1:.5g}, h2={h2:.5g}, h3={h3:.5g}"
        )

    r21 = h2 / h1
    r32 = h3 / h2
    notes: list[str] = []
    if r21 < 1.3 or r32 < 1.3:
        notes.append(
            f"refinement ratios r21={r21:.3f}, r32={r32:.3f} are below the "
            "recommended minimum of 1.3; discretisation error may be masked by "
            "iterative and round-off noise"
        )

    f1, f2, f3 = fine.value, medium.value, coarse.value
    eps21 = f2 - f1
    eps32 = f3 - f2

    if eps21 == 0.0 or eps32 == 0.0:
        return GciResult(
            kind=ConvergenceKind.DEGENERATE,
            apparent_order=float("nan"),
            extrapolated_value=f1,
            gci_fine_percent=float("nan"),
            gci_medium_percent=float("nan"),
            approx_error_percent=0.0,
            extrap_error_percent=float("nan"),
            r21=r21,
            r32=r32,
            ratio_R=float("nan"),
            h=(h1, h2, h3),
            values=(f1, f2, f3),
            asymptotic_ratio=float("nan"),
            notes=(*notes, "two grids gave identical values; order is undefined"),
        )

    ratio_R = eps21 / eps32
    if ratio_R < 0.0:
        kind = ConvergenceKind.OSCILLATORY
        notes.append(
            "oscillatory convergence: the solution does not approach the "
            "extrapolated value monotonically, so the GCI understates the "
            "true discretisation uncertainty"
        )
    elif ratio_R > 1.0:
        kind = ConvergenceKind.DIVERGENT
        notes.append(
            "divergent refinement: refining the grid moved the answer further, "
            "not closer; the extrapolated value is meaningless"
        )
    else:
        kind = ConvergenceKind.MONOTONIC

    p_raw, order_notes = _solve_apparent_order(eps21, eps32, r21, r32)
    notes.extend(order_notes)

    p = p_raw
    if clamp_order is not None:
        low, high = clamp_order
        if not math.isfinite(p) or p < low or p > high:
            notes.append(
                f"apparent order {p_raw:.3f} outside [{low}, {high}]; clamped for "
                "the GCI estimate. The solution is not in the asymptotic range."
            )
            p = min(max(p if math.isfinite(p) else low, low), high)

    denom21 = r21**p - 1.0
    denom32 = r32**p - 1.0
    f_ext21 = (r21**p * f1 - f2) / denom21 if denom21 != 0 else float("nan")

    scale1 = abs(f1) if abs(f1) > 1e-15 else 1.0
    scale2 = abs(f2) if abs(f2) > 1e-15 else 1.0
    e_a21 = abs(eps21 / scale1)
    e_a32 = abs(eps32 / scale2)
    e_ext21 = (
        abs((f_ext21 - f1) / f_ext21) if math.isfinite(f_ext21) and f_ext21 != 0 else float("nan")
    )

    gci21 = safety_factor * e_a21 / denom21 if denom21 > 0 else float("nan")
    gci32 = safety_factor * e_a32 / denom32 if denom32 > 0 else float("nan")

    asymptotic = (
        gci32 / (r21**p * gci21) if math.isfinite(gci21) and gci21 != 0 else float("nan")
    )

    return GciResult(
        kind=kind,
        apparent_order=p_raw,
        extrapolated_value=f_ext21,
        gci_fine_percent=100.0 * gci21,
        gci_medium_percent=100.0 * gci32,
        approx_error_percent=100.0 * e_a21,
        extrap_error_percent=100.0 * e_ext21,
        r21=r21,
        r32=r32,
        ratio_R=ratio_R,
        h=(h1, h2, h3),
        values=(f1, f2, f3),
        asymptotic_ratio=asymptotic,
        notes=tuple(notes),
    )
