"""SQLite provenance store.

Every evaluated design, every solver invocation and every validation gate result
is recorded here. The database is the project's memory: a drag coefficient with
no row in this database did not happen.

Two invariants are enforced in code rather than by convention:

1. A design that did not converge is stored with ``status = 'INVALID'`` and a
   ``NULL`` drag coefficient. The schema makes the alternative impossible via a
   CHECK constraint, so no code path can record a Cd for a failed run.
2. No optimization campaign may start unless the most recent validation gate
   passed. See :mod:`aeroloop.provenance.gate`.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from aeroloop.errors import ProvenanceError
from aeroloop.logging_setup import get_logger

log = get_logger(__name__)

SCHEMA_VERSION = 1

GateStatus = Literal["PASS", "FAIL"]
DesignStatus = Literal["VALID", "INVALID", "PENDING"]

def _require_rowid(cursor: sqlite3.Cursor) -> int:
    """Return the row id of the row just inserted.

    SQLite types ``lastrowid`` as optional; if it is ever None the insert did
    not happen and every downstream foreign key would be silently wrong.
    """
    if cursor.lastrowid is None:
        raise ProvenanceError("INSERT did not produce a row id")
    return int(cursor.lastrowid)


_SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- One row per execution of the Phase-0 validation gate.
CREATE TABLE IF NOT EXISTS gate_runs (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at     REAL NOT NULL,
    finished_at    REAL,
    status         TEXT NOT NULL CHECK (status IN ('PASS', 'FAIL', 'RUNNING')),
    code_version   TEXT NOT NULL,
    config_hash    TEXT NOT NULL,
    solver_version TEXT NOT NULL,
    report_path    TEXT,
    summary_json   TEXT NOT NULL DEFAULT '{}'
);

-- One row per validation case inside a gate run.
CREATE TABLE IF NOT EXISTS gate_cases (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    gate_run_id     INTEGER NOT NULL REFERENCES gate_runs(id) ON DELETE CASCADE,
    case_name       TEXT NOT NULL,
    family          TEXT NOT NULL,
    reference_value REAL,
    reference_source TEXT,
    computed_value  REAL,
    error_percent   REAL,
    within_tolerance INTEGER,
    converged       INTEGER NOT NULL,
    n_cells         INTEGER,
    detail_json     TEXT NOT NULL DEFAULT '{}'
);

-- One row per evaluated design.
CREATE TABLE IF NOT EXISTS designs (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign       TEXT NOT NULL,
    created_at     REAL NOT NULL,
    geometry_hash  TEXT NOT NULL,
    config_hash    TEXT NOT NULL,
    design_vector  TEXT NOT NULL,
    status         TEXT NOT NULL CHECK (status IN ('VALID', 'INVALID', 'PENDING')),
    source         TEXT NOT NULL,
    cd             REAL,
    cl             REAL,
    invalid_reason TEXT,
    solver_version TEXT,
    compute_seconds REAL,
    gate_run_id    INTEGER REFERENCES gate_runs(id),
    -- A design may only carry force coefficients if it is VALID, and a VALID
    -- design must carry them. This is the "no Cd for an unconverged run" rule,
    -- enforced by the database rather than trusted to the caller.
    CHECK (
        (status = 'VALID'   AND cd IS NOT NULL AND cl IS NOT NULL) OR
        (status = 'INVALID' AND cd IS NULL     AND cl IS NULL) OR
        (status = 'PENDING' AND cd IS NULL     AND cl IS NULL)
    ),
    CHECK (status <> 'INVALID' OR invalid_reason IS NOT NULL)
);

CREATE INDEX IF NOT EXISTS idx_designs_campaign ON designs(campaign, status);
CREATE INDEX IF NOT EXISTS idx_designs_geometry ON designs(geometry_hash);

-- One row per solver/utility invocation, for cost accounting and debugging.
CREATE TABLE IF NOT EXISTS runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    design_id   INTEGER REFERENCES designs(id) ON DELETE CASCADE,
    step        TEXT NOT NULL,
    started_at  REAL NOT NULL,
    seconds     REAL NOT NULL,
    returncode  INTEGER NOT NULL,
    n_processors INTEGER,
    log_path    TEXT,
    detail_json TEXT NOT NULL DEFAULT '{}'
);

-- Compute budget accounting, so an unattended loop cannot run indefinitely.
CREATE TABLE IF NOT EXISTS budget (
    campaign      TEXT PRIMARY KEY,
    limit_seconds REAL NOT NULL,
    used_seconds  REAL NOT NULL DEFAULT 0.0
);
"""


@dataclass(frozen=True)
class GateRecord:
    """A gate run as stored."""

    id: int
    started_at: float
    finished_at: float | None
    status: str
    code_version: str
    config_hash: str
    solver_version: str
    report_path: str | None
    summary: dict[str, Any]


class ProvenanceDB:
    """Thin, explicit wrapper over the SQLite provenance store."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        stored = self._conn.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()["value"]
        if int(stored) != SCHEMA_VERSION:
            raise ProvenanceError(
                f"provenance database {self.path} has schema version {stored}, "
                f"this build expects {SCHEMA_VERSION}"
            )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> ProvenanceDB:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Explicit transaction; rolls back on any exception."""
        self._conn.execute("BEGIN")
        try:
            yield self._conn
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        self._conn.execute("COMMIT")

    # ---------------------------------------------------------------- gates

    def start_gate(
        self, code_version: str, config_hash: str, solver_version: str
    ) -> int:
        """Open a gate run in the RUNNING state and return its id."""
        cur = self._conn.execute(
            "INSERT INTO gate_runs(started_at, status, code_version, config_hash, "
            "solver_version) VALUES (?, 'RUNNING', ?, ?, ?)",
            (time.time(), code_version, config_hash, solver_version),
        )
        gate_id = _require_rowid(cur)
        log.info("gate run started", extra={"gate_run_id": gate_id})
        return gate_id

    def record_gate_case(
        self,
        gate_run_id: int,
        case_name: str,
        family: str,
        converged: bool,
        reference_value: float | None = None,
        reference_source: str | None = None,
        computed_value: float | None = None,
        error_percent: float | None = None,
        within_tolerance: bool | None = None,
        n_cells: int | None = None,
        detail: dict[str, Any] | None = None,
    ) -> int:
        cur = self._conn.execute(
            "INSERT INTO gate_cases(gate_run_id, case_name, family, reference_value, "
            "reference_source, computed_value, error_percent, within_tolerance, "
            "converged, n_cells, detail_json) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                gate_run_id,
                case_name,
                family,
                reference_value,
                reference_source,
                computed_value,
                error_percent,
                None if within_tolerance is None else int(within_tolerance),
                int(converged),
                n_cells,
                json.dumps(detail or {}),
            ),
        )
        return _require_rowid(cur)

    def finish_gate(
        self,
        gate_run_id: int,
        status: GateStatus,
        summary: dict[str, Any],
        report_path: str | None = None,
    ) -> None:
        self._conn.execute(
            "UPDATE gate_runs SET finished_at = ?, status = ?, summary_json = ?, "
            "report_path = ? WHERE id = ?",
            (time.time(), status, json.dumps(summary), report_path, gate_run_id),
        )
        log.info(
            "gate run finished",
            extra={"gate_run_id": gate_run_id, "status": status, **summary},
        )

    def latest_gate(self) -> GateRecord | None:
        """Most recently *finished* gate run, or None if there has never been one."""
        row = self._conn.execute(
            "SELECT * FROM gate_runs WHERE finished_at IS NOT NULL "
            "ORDER BY finished_at DESC, id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        return GateRecord(
            id=row["id"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            status=row["status"],
            code_version=row["code_version"],
            config_hash=row["config_hash"],
            solver_version=row["solver_version"],
            report_path=row["report_path"],
            summary=json.loads(row["summary_json"]),
        )

    def gate_cases(self, gate_run_id: int) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM gate_cases WHERE gate_run_id = ? ORDER BY id", (gate_run_id,)
        ).fetchall()
        out = []
        for row in rows:
            record = dict(row)
            record["detail"] = json.loads(record.pop("detail_json"))
            out.append(record)
        return out

    # -------------------------------------------------------------- designs

    def record_design(
        self,
        campaign: str,
        geometry_hash: str,
        config_hash: str,
        design_vector: dict[str, float],
        status: DesignStatus,
        source: str,
        cd: float | None = None,
        cl: float | None = None,
        invalid_reason: str | None = None,
        solver_version: str | None = None,
        compute_seconds: float | None = None,
        gate_run_id: int | None = None,
    ) -> int:
        """Insert one evaluated design.

        Raises:
            ProvenanceError: If the record violates the VALID/INVALID
                coefficient invariant.
        """
        try:
            cur = self._conn.execute(
                "INSERT INTO designs(campaign, created_at, geometry_hash, config_hash, "
                "design_vector, status, source, cd, cl, invalid_reason, solver_version, "
                "compute_seconds, gate_run_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    campaign,
                    time.time(),
                    geometry_hash,
                    config_hash,
                    json.dumps(design_vector, sort_keys=True),
                    status,
                    source,
                    cd,
                    cl,
                    invalid_reason,
                    solver_version,
                    compute_seconds,
                    gate_run_id,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise ProvenanceError(
                f"refusing to record design (campaign={campaign!r}, status={status!r}, "
                f"cd={cd!r}, cl={cl!r}): {exc}. An INVALID design must not carry "
                "force coefficients, and a VALID one must."
            ) from exc
        return _require_rowid(cur)

    def record_run(
        self,
        step: str,
        seconds: float,
        returncode: int,
        design_id: int | None = None,
        n_processors: int | None = None,
        log_path: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> int:
        cur = self._conn.execute(
            "INSERT INTO runs(design_id, step, started_at, seconds, returncode, "
            "n_processors, log_path, detail_json) VALUES (?,?,?,?,?,?,?,?)",
            (
                design_id,
                step,
                time.time() - seconds,
                seconds,
                returncode,
                n_processors,
                log_path,
                json.dumps(detail or {}),
            ),
        )
        return _require_rowid(cur)

    # --------------------------------------------------------------- budget

    def set_budget(self, campaign: str, limit_seconds: float) -> None:
        self._conn.execute(
            "INSERT INTO budget(campaign, limit_seconds) VALUES (?, ?) "
            "ON CONFLICT(campaign) DO UPDATE SET limit_seconds = excluded.limit_seconds",
            (campaign, limit_seconds),
        )

    def consume_budget(self, campaign: str, seconds: float) -> float:
        """Add to the used budget and return the remaining seconds."""
        row = self._conn.execute(
            "SELECT limit_seconds, used_seconds FROM budget WHERE campaign = ?",
            (campaign,),
        ).fetchone()
        if row is None:
            raise ProvenanceError(
                f"no compute budget set for campaign {campaign!r}; refusing to run. "
                "Call set_budget() first -- an unbounded campaign can exhaust an "
                "entire compute grant unattended."
            )
        used = float(row["used_seconds"]) + seconds
        self._conn.execute(
            "UPDATE budget SET used_seconds = ? WHERE campaign = ?", (used, campaign)
        )
        return float(row["limit_seconds"]) - used

    def budget_remaining(self, campaign: str) -> float:
        row = self._conn.execute(
            "SELECT limit_seconds, used_seconds FROM budget WHERE campaign = ?",
            (campaign,),
        ).fetchone()
        if row is None:
            raise ProvenanceError(f"no compute budget set for campaign {campaign!r}")
        return float(row["limit_seconds"]) - float(row["used_seconds"])
