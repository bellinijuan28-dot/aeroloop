# aeroloop

Reproducible, high-fidelity aerodynamic shape optimization: geometry in,
optimized geometry out, with full traceability of how it got there and CFD
validation of the result.

**Status: Phase 0 (validation gate). The gate is implemented and currently
FAILS, which is the correct and intended state — see
[Phase 0 status](#phase-0-status) below.** No optimization code exists yet, by
design: the gate must pass first, and the codebase enforces that in software
rather than by convention.

## The core rule

> An optimizer coupled to a mis-configured solver produces results with the
> appearance of engineering and the content of noise.

Every optimization entry point calls
`aeroloop.provenance.gate.require_passing_gate()`, which raises `GateError`
unless the most recent validation gate recorded in the provenance database
passed. This is a precondition checked in code, not a checklist item.

```
$ python -m aeroloop.validation.cli status
optimization is BLOCKED:
optimization is blocked: the most recent validation gate (id=1, ...) is FAIL.
Failing cases: ... Fix the CFD setup and re-run the gate; do not bypass this check.
```

## Architecture

Two-level optimization with active learning. Level A explores cheaply on a
surrogate; Level B refines expensively with a discrete adjoint, whose gradient
costs roughly one CFD solve regardless of the number of design variables. Every
Level-B primal solution is fed back into the surrogate's training set.

```
scan/STL → watertight mesh → FFD parameterisation (pyGeo)
                                    ↓
        ┌───────────────────────────┴───────────────────────────┐
   LEVEL A: exploration                          LEVEL B: exploitation
   DoMINO surrogate (GPU)                        discrete adjoint (DAFoam)
   ~seconds per design                           ~1 CFD cost per gradient
   Sobol + CMA-ES/BO                             SLSQP via pyoptsparse
   sweeps 10^3–10^4 designs                      hundreds of design variables
        └──────── top-k diverse candidates ──────────────┘
                                    ↓
                  every primal solution → surrogate training set
```

## Phase 0 status

The gate scores two families of reference case. Its verdict, the evidence, and
the caveats are written to `reports/validation_report.html`.

| Component | State |
|---|---|
| Ahmed body geometry generator | working, dimensionally verified against SAE 840300 |
| OpenFOAM case generation (blockMesh/snappy/simpleFoam) | working, fully code-generated |
| Mesh + solve orchestration, retry with relaxation | working |
| Convergence assessment (forces + residuals) | working |
| Richardson extrapolation / GCI | working, verified against the published worked example |
| Provenance DB + gate enforcement | working |
| HTML validation report | working |
| Ahmed 25° / 35° scored against experiment | **partial** — see below |
| 5 DrivAerML runs reproduced | **not run** — see below |

### Why the gate fails

1. **DrivAerML cases are not reproduced.** Reference coefficients for runs 1–5
   are downloaded and parsed correctly, but the corresponding CFD has not been
   run. A usable DrivAer RANS mesh is tens of millions of cells; that is a
   cluster job, not something a 4-core box can produce.
2. **The 35° Ahmed reference value is unverified.** ERCOFTAC AC1-05 records that
   the 35° configuration was measured by Lienhart & Becker and by Meile et al.,
   but neither numeric value could be retrieved from an accessible source. Rather
   than invent one, `aeroloop.validation.references` marks it `UNVERIFIED` and
   the gate refuses to score that case. Supply it via
   `--reference-override 35.0=<Cd>` or `conf/validation/gate.yaml`.

Both are blocking by design. A gate that passes on missing evidence is worse
than no gate.

### Reference data provenance

Every reference value carries a status: `PRIMARY` (read from the original
publication), `SECONDARY` (quoted by a reputable third party that names the
primary source), or `UNVERIFIED` (refuses to score).

Note that independent published measurements of the same nominal Ahmed
configuration differ by roughly the size of the ±5% acceptance band. "Within 5%
of experiment" is therefore ambiguous unless the experiment is named — which is
why the source travels with the number.

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install -e '.[dev]'

# Run one validation case (needs Docker; pulls opencfd/openfoam-default:2406)
python scripts/run_ahmed.py --slant 25 --level coarse --iterations 2000

# Score everything, write the report, record the verdict
python -m aeroloop.validation.cli run

# Check whether optimization is permitted
python -m aeroloop.validation.cli status
```

## Layout

```
aeroloop/
  geom/         Ahmed reference body; scan ingest (Phase 1)
  cfd/          OpenFOAM case generation, container execution, force extraction
  validation/   reference data, GCI, campaign scoring, HTML report, CLI
  provenance/   SQLite store and gate enforcement
conf/           Hydra configs; all physical constants, units in the key names
docker/         container definitions
scripts/        run drivers
tests/          unit tests
```

## Dependency traps worth knowing

* `pip install pygeo` installs an **unrelated** 2016 package by a different
  author. MDO Lab's pyGeo ships only from `github.com/mdolab/pygeo`.
* PhysicsNeMo is `nvidia-physicsnemo` on PyPI, not `physicsnemo`.
* `idwarp`, `pyoptsparse`, `dafoam` and `physicsnemo-curator` are not on PyPI at
  all and must be built against the matching OpenFOAM/PETSc.

These are pinned in the container definitions rather than in `pyproject.toml`,
which documents them in a comment block so nobody re-adds the wrong one.

## Engineering rules

1. Fail loudly. No silent defaults, no `except: pass`. A design whose CFD did
   not converge is `INVALID` and is **never** assigned a Cd — enforced by a
   `CHECK` constraint in the provenance schema, not by caller discipline.
2. Type hints everywhere; `mypy --strict`.
3. Structured JSON logging throughout.
4. Every physical and numerical constant lives in YAML with its unit in the key
   name.
5. No proprietary dependencies. The whole stack runs on a clean machine with
   Docker.
