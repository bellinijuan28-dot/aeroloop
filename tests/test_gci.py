"""Verification of the Richardson / GCI implementation."""

from __future__ import annotations

import math

import pytest

from aeroloop.errors import ConfigError
from aeroloop.validation.gci import ConvergenceKind, Grid, grid_convergence

# Worked example 1 of Celik et al. (2008), J. Fluids Eng. 130(7): r21 = 1.5,
# r32 = 1.3333, phi = 6.063 / 5.972 / 5.863. The paper reports p = 1.53,
# phi_ext21 = 6.1685, e_a21 = 1.5%, e_ext21 = 1.7%, GCI_fine = 2.2%.
# Cell counts are chosen so that (V/N)^(1/3) reproduces those ratios exactly.
_V = 1.0
_CELIK = {
    "fine": Grid("fine", n_cells=3_375_000, domain_volume_m3=_V, value=6.063),
    "medium": Grid("medium", n_cells=1_000_000, domain_volume_m3=_V, value=5.972),
    "coarse": Grid("coarse", n_cells=421_875, domain_volume_m3=_V, value=5.863),
}


def test_matches_published_worked_example() -> None:
    result = grid_convergence(**_CELIK)
    assert result.kind is ConvergenceKind.MONOTONIC
    assert result.r21 == pytest.approx(1.5, abs=1e-9)
    assert result.r32 == pytest.approx(4.0 / 3.0, abs=1e-9)
    assert result.apparent_order == pytest.approx(1.53, abs=0.01)
    assert result.extrapolated_value == pytest.approx(6.1685, abs=1e-4)
    assert result.approx_error_percent == pytest.approx(1.5, abs=0.05)
    assert result.extrap_error_percent == pytest.approx(1.7, abs=0.05)
    assert result.gci_fine_percent == pytest.approx(2.2, abs=0.05)
    assert result.reliable


def test_grids_must_be_ordered_finest_first() -> None:
    swapped = {
        "fine": _CELIK["coarse"], "medium": _CELIK["medium"], "coarse": _CELIK["fine"]
    }
    with pytest.raises(ConfigError, match="finest to coarsest"):
        grid_convergence(**swapped)


def test_oscillatory_convergence_is_flagged() -> None:
    result = grid_convergence(
        fine=Grid("fine", 3_375_000, _V, 6.00),
        medium=Grid("medium", 1_000_000, _V, 6.10),
        coarse=Grid("coarse", 421_875, _V, 6.02),
    )
    assert result.kind is ConvergenceKind.OSCILLATORY
    assert not result.reliable
    assert any("oscillatory" in note for note in result.notes)


def test_divergent_refinement_is_flagged() -> None:
    # Each refinement moves the answer further than the last: |eps21| > |eps32|.
    result = grid_convergence(
        fine=Grid("fine", 3_375_000, _V, 6.50),
        medium=Grid("medium", 1_000_000, _V, 6.00),
        coarse=Grid("coarse", 421_875, _V, 5.90),
    )
    assert result.kind is ConvergenceKind.DIVERGENT
    assert not result.reliable


def test_identical_values_are_degenerate_not_perfect() -> None:
    result = grid_convergence(
        fine=Grid("fine", 3_375_000, _V, 6.0),
        medium=Grid("medium", 1_000_000, _V, 6.0),
        coarse=Grid("coarse", 421_875, _V, 5.9),
    )
    assert result.kind is ConvergenceKind.DEGENERATE
    assert math.isnan(result.apparent_order)
    assert not result.reliable


def test_low_refinement_ratio_is_noted() -> None:
    # r ~ 1.1, below the recommended 1.3.
    result = grid_convergence(
        fine=Grid("fine", 1_331_000, _V, 6.00),
        medium=Grid("medium", 1_000_000, _V, 6.02),
        coarse=Grid("coarse", 751_315, _V, 6.05),
    )
    assert any("below the recommended minimum" in note for note in result.notes)


def test_zero_cells_is_rejected() -> None:
    with pytest.raises(ConfigError, match="cells"):
        _ = Grid("bad", 0, _V, 1.0).h
