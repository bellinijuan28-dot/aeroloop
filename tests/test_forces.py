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
