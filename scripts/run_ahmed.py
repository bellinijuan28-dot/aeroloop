#!/usr/bin/env python
"""Run one Ahmed-body validation case end to end.

Usage:
    python scripts/run_ahmed.py --slant 25 --level coarse --iterations 2000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from aeroloop.cfd import forces  # noqa: E402
from aeroloop.cfd.runner import ContainerRuntime, run_case  # noqa: E402
from aeroloop.logging_setup import configure, get_logger  # noqa: E402
from aeroloop.validation.ahmed_case import (  # noqa: E402
    DEFAULT_LEVELS,
    blockage_ratio,
    build_spec,
)

log = get_logger("run_ahmed")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slant", type=float, required=True)
    parser.add_argument("--level", required=True, choices=[lv.name for lv in DEFAULT_LEVELS])
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--procs", type=int, default=4)
    parser.add_argument("--regime", choices=["steady", "transient"], default="steady")
    parser.add_argument("--runs-dir", default=str(REPO / "runs" / "ahmed"))
    args = parser.parse_args()

    configure("INFO")
    level = next(lv for lv in DEFAULT_LEVELS if lv.name == args.level)
    runs_dir = Path(args.runs_dir)

    spec, geom = build_spec(
        slant_angle_deg=args.slant,
        level=level,
        stl_dir=runs_dir / "stl",
        n_processors=args.procs,
        end_iteration=args.iterations,
        regime=args.regime,
    )
    case_dir = runs_dir / spec.name

    log.info(
        "campaign case start",
        extra={
            "case": spec.name,
            "base_cell_m": level.base_cell_m,
            "blockage_ratio": blockage_ratio(spec, geom),
            "reynolds": spec.flow.reynolds(geom.length_m),
        },
    )

    stats, effective, steps = run_case(case_dir, spec, ContainerRuntime())
    if spec.transient is not None:
        result = forces.assess_transient(
            case_dir,
            averaging_start_s=spec.transient.averaging_start_s,
            body_length_m=geom.length_m,
            u_inf_m_s=spec.flow.u_inf_m_s,
            symmetry_factor=spec.forces.symmetry_factor,
        )
    else:
        result = forces.assess(case_dir, symmetry_factor=spec.forces.symmetry_factor)

    payload = {
        "case": spec.name,
        "slant_angle_deg": args.slant,
        "level": level.name,
        "regime": args.regime,
        "base_cell_m": level.base_cell_m,
        "n_cells": stats.n_cells,
        "max_non_ortho": stats.max_non_ortho,
        "max_skewness": stats.max_skewness,
        "mesh_relaxed": effective.mesh != spec.mesh,
        "n_layers_effective": effective.mesh.n_layers,
        "blockage_ratio": blockage_ratio(spec, geom),
        "seconds": {s.step: round(s.seconds, 1) for s in steps},
        **result.as_dict(),
    }
    out = case_dir.parent / f"{spec.name}.result.json"
    out.write_text(json.dumps(payload, indent=2))
    log.info("campaign case done", extra=payload)
    print(json.dumps(payload, indent=2))
    return 0 if result.converged else 2


if __name__ == "__main__":
    raise SystemExit(main())
