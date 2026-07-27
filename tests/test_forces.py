"""Force-coefficient parsing and convergence assessment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aeroloop.cfd import forces
from aeroloop.errors import ConvergenceError, SolverError


def _write_coefficients(case_dir: Path, cd: np.ndarray, cl: np.ndarray) -> None:
    out = case_dir / "postProcessing" / "forceCoeffs" / "0"
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Force coefficients", "# Time\tCd\tCl"]
    for i, (drag, lift) in enumerate(zip(cd, cl, strict=True), start=1):
        lines.append(f"{i}\t{drag:.8e}\t{lift:.8e}")
    (out / "coefficient.dat").write_text("\n".join(lines) + "\n")


def _write_solver_info(case_dir: Path, residual: float) -> None:
    out = case_dir / "postProcessing" / "solverInfo" / "0"
    out.mkdir(parents=True, exist_ok=True)
    # Deliberately includes the string columns that OpenFOAM really writes.
    header = "# Time\tU_solver\tUx_initial\tUx_final\tU_converged\tp_solver\tp_initial"
    rows = [
        f"{i}\tsmoothSolver\t{residual:.8e}\t1e-9\tfalse\tGAMG\t{residual:.8e}"
        for i in range(1, 601)
    ]
    (out / "solverInfo.dat").write_text("\n".join(["# Solver information", header, *rows]) + "\n")


def test_string_columns_do_not_discard_every_row(tmp_path: Path) -> None:
    """solverInfo mixes solver names and booleans with numbers."""
    _write_solver_info(tmp_path, 1e-6)
    residuals = forces.read_final_residuals(tmp_path)
    assert residuals["Ux"] == pytest.approx(1e-6)
    assert residuals["p"] == pytest.approx(1e-6)


def test_converged_run_is_accepted(tmp_path: Path) -> None:
    n = 600
    cd = 0.15 + 1e-7 * np.random.default_rng(0).standard_normal(n)
    cl = 0.10 + 1e-7 * np.random.default_rng(1).standard_normal(n)
    _write_coefficients(tmp_path, cd, cl)
    _write_solver_info(tmp_path, 1e-6)

    result = forces.assess(tmp_path, symmetry_factor=2.0)
    assert result.converged, result.reason
    # symmetry_factor doubles the half-model coefficients.
    assert result.cd == pytest.approx(0.30, abs=1e-3)
    assert result.cl == pytest.approx(0.20, abs=1e-3)


def test_drifting_cd_is_rejected(tmp_path: Path) -> None:
    n = 600
    cd = np.linspace(0.15, 0.20, n)  # still marching upward
    _write_coefficients(tmp_path, cd, np.full(n, 0.1))
    _write_solver_info(tmp_path, 1e-6)

    result = forces.assess(tmp_path)
    assert not result.converged
    assert "drifting" in result.reason


def test_oscillating_cd_is_rejected(tmp_path: Path) -> None:
    n = 600
    cd = 0.15 + 0.02 * np.sin(np.arange(n) * 0.5)
    _write_coefficients(tmp_path, cd, np.full(n, 0.1))
    _write_solver_info(tmp_path, 1e-6)

    result = forces.assess(tmp_path)
    assert not result.converged
    assert "oscillating" in result.reason


def test_low_residuals_alone_do_not_certify_convergence(tmp_path: Path) -> None:
    """The whole point: residuals can be tiny while the forces still drift."""
    n = 600
    cd = np.linspace(0.15, 0.19, n)
    _write_coefficients(tmp_path, cd, np.full(n, 0.1))
    _write_solver_info(tmp_path, 1e-12)  # excellent residuals

    result = forces.assess(tmp_path)
    assert not result.converged
    assert "drifting" in result.reason


def test_high_residuals_are_rejected(tmp_path: Path) -> None:
    n = 600
    cd = np.full(n, 0.15)
    _write_coefficients(tmp_path, cd, np.full(n, 0.1))
    _write_solver_info(tmp_path, 1e-1)

    result = forces.assess(tmp_path)
    assert not result.converged
    assert "residual" in result.reason


def test_require_converged_raises(tmp_path: Path) -> None:
    n = 600
    _write_coefficients(tmp_path, np.linspace(0.15, 0.25, n), np.full(n, 0.1))
    _write_solver_info(tmp_path, 1e-6)
    with pytest.raises(ConvergenceError):
        forces.require_converged(tmp_path)


def test_missing_output_raises(tmp_path: Path) -> None:
    with pytest.raises(SolverError, match="did not run"):
        forces.read_coefficients(tmp_path)


# --------------------------------------------------------------------- URANS


def _write_transient(case_dir: Path, times: np.ndarray, cd: np.ndarray) -> None:
    out = case_dir / "postProcessing" / "forceCoeffs" / "0"
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Force coefficients", "# Time\tCd\tCl"]
    for t, drag in zip(times, cd, strict=True):
        lines.append(f"{t:.8e}\t{drag:.8e}\t{0.1:.8e}")
    (out / "coefficient.dat").write_text("\n".join(lines) + "\n")


_L = 1.044
_U = 40.0


def test_transient_average_uses_only_the_window(tmp_path: Path) -> None:
    times = np.linspace(0.0, 0.8, 4000)
    # Startup transient at 1.0, settled physics at 0.15.
    cd = np.where(times < 0.3, 1.0, 0.15)
    _write_transient(tmp_path, times, cd)

    result = forces.assess_transient(
        tmp_path, averaging_start_s=0.3, body_length_m=_L, u_inf_m_s=_U,
        symmetry_factor=2.0,
    )
    assert result.converged, result.reason
    # The 1.0 startup values must not contaminate the mean.
    assert result.cd == pytest.approx(0.30, abs=1e-6)


def test_physical_oscillation_is_not_a_failure(tmp_path: Path) -> None:
    """A shedding wake makes Cd oscillate; that is the physics, not an error."""
    times = np.linspace(0.0, 0.8, 4000)
    cd = 0.15 + 0.03 * np.sin(times * 2 * np.pi * 200.0)
    _write_transient(tmp_path, times, cd)

    result = forces.assess_transient(
        tmp_path, averaging_start_s=0.3, body_length_m=_L, u_inf_m_s=_U,
    )
    assert result.converged, result.reason
    assert result.cd == pytest.approx(0.15, abs=2e-3)
    # The fluctuation is reported, not judged.
    assert result.cd_std > 0.01


def test_drifting_time_average_is_rejected(tmp_path: Path) -> None:
    times = np.linspace(0.0, 0.8, 4000)
    cd = 0.15 + 0.5 * times  # mean still climbing through the window
    _write_transient(tmp_path, times, cd)

    result = forces.assess_transient(
        tmp_path, averaging_start_s=0.3, body_length_m=_L, u_inf_m_s=_U,
    )
    assert not result.converged
    assert "has not settled" in result.reason


def test_too_few_convective_times_is_rejected(tmp_path: Path) -> None:
    # Window of 0.02 s is under one convective time (L/U = 26.1 ms).
    times = np.linspace(0.0, 0.32, 4000)
    _write_transient(tmp_path, times, np.full(4000, 0.15))

    result = forces.assess_transient(
        tmp_path, averaging_start_s=0.3, body_length_m=_L, u_inf_m_s=_U,
    )
    assert not result.converged
    assert "convective times" in result.reason


def test_averaging_start_after_the_run_end_is_rejected(tmp_path: Path) -> None:
    times = np.linspace(0.0, 0.2, 500)
    _write_transient(tmp_path, times, np.full(500, 0.15))

    result = forces.assess_transient(
        tmp_path, averaging_start_s=0.3, body_length_m=_L, u_inf_m_s=_U,
    )
    assert not result.converged
    assert "no samples after" in result.reason
