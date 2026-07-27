"""Command-line entry point for the Phase-0 validation gate.

    python -m aeroloop.validation.cli run
    python -m aeroloop.validation.cli status
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from aeroloop.cfd.runner import DEFAULT_IMAGE
from aeroloop.errors import GateError, ReferenceDataError
from aeroloop.logging_setup import configure, get_logger
from aeroloop.provenance.db import ProvenanceDB
from aeroloop.provenance.gate import code_version, require_passing_gate
from aeroloop.validation import campaign, report
from aeroloop.validation.ahmed_case import DEFAULT_LEVELS
from aeroloop.validation.drivaerml import fetch_runs

log = get_logger("aeroloop.validation.cli")

REPO = Path(__file__).resolve().parents[2]


def detect_solver_version(image: str = DEFAULT_IMAGE) -> str:
    """Ask the container which OpenFOAM build it carries."""
    try:
        out = subprocess.run(
            ["docker", "run", "--rm", image, "bash", "-lc", "echo $WM_PROJECT_VERSION"],
            capture_output=True, text=True, timeout=180, check=True,
        ).stdout.strip()
        return f"OpenFOAM-{out}" if out else f"unknown ({image})"
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return f"unknown ({image})"


def cmd_run(args: argparse.Namespace) -> int:
    criteria = campaign.GateCriteria(
        max_cd_error_percent=args.tolerance,
        max_gci_percent=args.max_gci,
        required_drivaerml_runs=len(args.drivaerml_runs),
    )
    overrides: dict[float, float] = {}
    if args.reference_override:
        for item in args.reference_override:
            angle, value = item.split("=", 1)
            overrides[float(angle)] = float(value)

    runs_dir = Path(args.runs_dir)
    ahmed_cases, gci = campaign.evaluate_ahmed(
        runs_dir=runs_dir,
        criteria=criteria,
        angles=tuple(args.angles),
        levels=DEFAULT_LEVELS,
        reference_overrides=overrides or None,
    )

    try:
        reference_runs = fetch_runs(args.drivaerml_runs, Path(args.drivaerml_cache))
    except ReferenceDataError as exc:
        log.error("drivaerml references unavailable", extra={"error": str(exc)})
        reference_runs = []
    drivaerml_cases = campaign.evaluate_drivaerml(reference_runs, results_dir=runs_dir)

    status, blocking, caveats = campaign.decide(ahmed_cases, drivaerml_cases, gci, criteria)
    if not reference_runs:
        blocking.append("DrivAerML reference data could not be downloaded")

    outcome = campaign.GateOutcome(
        status=status,
        criteria=criteria,
        ahmed=ahmed_cases,
        drivaerml=drivaerml_cases,
        gci=gci,
        blocking_reasons=blocking,
        caveats=[*caveats, *campaign.standard_caveats()],
        code_version=code_version(REPO),
        solver_version=detect_solver_version(),
        config_hash=campaign.build_config_hash(criteria),
    )

    report_path = Path(args.report)
    report.write(outcome, report_path)

    with ProvenanceDB(args.db) as db:
        gate_id = campaign.record(db, outcome, report_path)

    print(f"gate: {outcome.status}  (gate_run_id={gate_id})")
    print(f"report: {report_path}")
    for reason in outcome.blocking_reasons:
        print(f"  BLOCKING: {reason}")
    return 0 if outcome.passed else 1


def cmd_status(args: argparse.Namespace) -> int:
    with ProvenanceDB(args.db) as db:
        latest = db.latest_gate()
        if latest is None:
            print("no gate has ever been run")
            return 1
        print(json.dumps({
            "id": latest.id,
            "status": latest.status,
            "code_version": latest.code_version,
            "solver_version": latest.solver_version,
            "report_path": latest.report_path,
            "summary": latest.summary,
        }, indent=2, default=str))
        try:
            require_passing_gate(db, operation="optimization")
            print("\noptimization is UNBLOCKED")
        except GateError as exc:
            print(f"\noptimization is BLOCKED:\n{exc}")
            return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aeroloop-validate")
    parser.add_argument("--db", default=str(REPO / "provenance.sqlite"))
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="score the validation cases and write the report")
    run.add_argument("--runs-dir", default=str(REPO / "runs" / "ahmed"))
    run.add_argument("--report", default=str(REPO / "reports" / "validation_report.html"))
    run.add_argument("--angles", type=float, nargs="+", default=[25.0, 35.0])
    run.add_argument("--tolerance", type=float, default=5.0)
    run.add_argument("--max-gci", type=float, default=3.0)
    run.add_argument("--drivaerml-runs", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    run.add_argument("--drivaerml-cache", default=str(REPO / "data" / "drivaerml_ref"))
    run.add_argument(
        "--reference-override",
        nargs="*",
        help="ANGLE=CD pairs supplying reference values this build could not verify",
    )
    run.set_defaults(func=cmd_run)

    status = sub.add_parser("status", help="print the latest gate verdict")
    status.set_defaults(func=cmd_status)

    args = parser.parse_args(argv)
    configure("INFO")
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
