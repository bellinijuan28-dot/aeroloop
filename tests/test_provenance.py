"""Provenance invariants and gate enforcement."""

from __future__ import annotations

from pathlib import Path

import pytest

from aeroloop.errors import GateError, ProvenanceError
from aeroloop.provenance.db import ProvenanceDB
from aeroloop.provenance.gate import require_passing_gate


@pytest.fixture()
def db(tmp_path: Path):
    with ProvenanceDB(tmp_path / "p.sqlite") as handle:
        yield handle


def test_optimization_blocked_when_no_gate_has_run(db: ProvenanceDB) -> None:
    with pytest.raises(GateError, match="no validation gate has ever been run"):
        require_passing_gate(db, operation="optimization")


def test_optimization_blocked_when_latest_gate_failed(db: ProvenanceDB) -> None:
    gate_id = db.start_gate("abc123", "cfg", "OpenFOAM-v2406")
    db.record_gate_case(
        gate_id, "ahmed_25deg_fine", "ahmed", converged=True,
        reference_value=0.299, computed_value=0.41, error_percent=37.0,
        within_tolerance=False,
    )
    db.finish_gate(gate_id, "FAIL", {"blocking_reasons": ["Cd error"]})

    with pytest.raises(GateError) as exc:
        require_passing_gate(db, operation="optimization")
    assert "ahmed_25deg_fine" in str(exc.value)


def test_optimization_allowed_after_a_passing_gate(db: ProvenanceDB) -> None:
    gate_id = db.start_gate("abc123", "cfg", "OpenFOAM-v2406")
    db.finish_gate(gate_id, "PASS", {})
    record = require_passing_gate(db, operation="optimization")
    assert record.status == "PASS"


def test_a_later_failing_gate_re_blocks_optimization(db: ProvenanceDB) -> None:
    """A pass is not permanent: the *most recent* gate governs."""
    first = db.start_gate("v1", "cfg", "OpenFOAM-v2406")
    db.finish_gate(first, "PASS", {})
    second = db.start_gate("v2", "cfg", "OpenFOAM-v2406")
    db.finish_gate(second, "FAIL", {"blocking_reasons": ["regression"]})

    with pytest.raises(GateError):
        require_passing_gate(db, operation="optimization")


def test_invalid_design_cannot_carry_a_drag_coefficient(db: ProvenanceDB) -> None:
    """The core rule: an unconverged run gets no Cd, enforced by the schema."""
    with pytest.raises(ProvenanceError, match="must not carry force coefficients"):
        db.record_design(
            campaign="c", geometry_hash="g", config_hash="h",
            design_vector={"x": 1.0}, status="INVALID", source="test",
            cd=0.31, cl=0.1, invalid_reason="diverged",
        )


def test_valid_design_requires_coefficients(db: ProvenanceDB) -> None:
    with pytest.raises(ProvenanceError):
        db.record_design(
            campaign="c", geometry_hash="g", config_hash="h",
            design_vector={"x": 1.0}, status="VALID", source="test",
        )


def test_invalid_design_requires_a_reason(db: ProvenanceDB) -> None:
    with pytest.raises(ProvenanceError):
        db.record_design(
            campaign="c", geometry_hash="g", config_hash="h",
            design_vector={"x": 1.0}, status="INVALID", source="test",
        )


def test_invalid_design_is_recorded_with_a_reason(db: ProvenanceDB) -> None:
    design_id = db.record_design(
        campaign="c", geometry_hash="g", config_hash="h",
        design_vector={"x": 1.0}, status="INVALID", source="test",
        invalid_reason="Cd still drifting",
    )
    assert design_id > 0


def test_budget_must_be_set_before_consumption(db: ProvenanceDB) -> None:
    with pytest.raises(ProvenanceError, match="no compute budget"):
        db.consume_budget("campaign-x", 100.0)


def test_budget_is_decremented(db: ProvenanceDB) -> None:
    db.set_budget("c", 1000.0)
    assert db.consume_budget("c", 400.0) == pytest.approx(600.0)
    assert db.budget_remaining("c") == pytest.approx(600.0)
