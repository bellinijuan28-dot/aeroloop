"""Validation-gate enforcement.

The Phase-0 gate is not a convention or a checklist item. It is a precondition
checked in code at the entry point of anything that consumes CFD results for
optimization. An optimizer driving a mis-configured solver produces output that
looks like engineering and is noise; the only defence is to make the unvalidated
path impossible to execute.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from aeroloop.errors import GateError
from aeroloop.logging_setup import get_logger
from aeroloop.provenance.db import GateRecord, ProvenanceDB

log = get_logger(__name__)


def code_version(repo: Path | None = None) -> str:
    """Return the current git revision, with a dirty marker.

    A gate result is only meaningful if you know which code produced it.
    """
    repo = repo or Path(__file__).resolve().parents[2]
    try:
        rev = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return f"{rev}{'-dirty' if dirty else ''}"


def config_hash(config: dict[str, Any]) -> str:
    """Stable hash of a configuration dictionary."""
    blob = json.dumps(config, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def geometry_hash(path: Path) -> str:
    """SHA-256 of a geometry file's bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def require_passing_gate(db: ProvenanceDB, *, operation: str) -> GateRecord:
    """Assert that the most recent validation gate passed.

    Call this at the top of every entry point that runs an optimization, trains
    or fine-tunes the surrogate on CFD data, or otherwise treats solver output
    as trustworthy.

    Args:
        db: The provenance database.
        operation: Human-readable name of the blocked operation, used in the
            error message.

    Returns:
        The passing :class:`GateRecord`.

    Raises:
        GateError: If no gate has ever run, or the most recent one failed.
    """
    latest = db.latest_gate()
    if latest is None:
        raise GateError(
            f"{operation} is blocked: no validation gate has ever been run against "
            f"this provenance database ({db.path}). Run the Phase-0 gate first "
            "(`python -m aeroloop.validation.cli run`)."
        )
    if latest.status != "PASS":
        failed = [
            case["case_name"]
            for case in db.gate_cases(latest.id)
            if not case["within_tolerance"] or not case["converged"]
        ]
        raise GateError(
            f"{operation} is blocked: the most recent validation gate "
            f"(id={latest.id}, code={latest.code_version}) is {latest.status}. "
            f"Failing cases: {', '.join(failed) or 'see report'}. "
            f"Report: {latest.report_path or 'not written'}. "
            "Fix the CFD setup and re-run the gate; do not bypass this check."
        )

    log.info(
        "gate check passed",
        extra={
            "operation": operation,
            "gate_run_id": latest.id,
            "gate_code_version": latest.code_version,
            "gate_solver_version": latest.solver_version,
        },
    )
    return latest


def warn_if_gate_is_stale(db: ProvenanceDB, current_code_version: str) -> None:
    """Log loudly when the passing gate was produced by different code.

    Not fatal on its own -- plenty of commits do not touch the solver setup --
    but a silent mismatch between the validated code and the running code is
    exactly how a validated pipeline stops being validated.
    """
    latest = db.latest_gate()
    if latest is None or latest.code_version == current_code_version:
        return
    log.warning(
        "validation gate was produced by a different code version",
        extra={
            "gate_code_version": latest.code_version,
            "current_code_version": current_code_version,
            "gate_run_id": latest.id,
        },
    )
