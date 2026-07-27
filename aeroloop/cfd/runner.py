"""Execution of OpenFOAM cases inside a container.

The runner never falls back to a "close enough" result. A meshing or solver
failure raises, and the caller records the design as INVALID. Mesh generation is
the one place where a bounded, *logged* retry with relaxed controls is allowed,
because snappyHexMesh layer addition legitimately fails on some deformed
geometries and the relaxation is a documented change of numerics, not a change
of physics.
"""

from __future__ import annotations

import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TypeVar

from aeroloop.cfd.case import CaseSpec, MeshSpec, background_grid, write_case
from aeroloop.errors import MeshError, SolverError
from aeroloop.logging_setup import get_logger

log = get_logger(__name__)

DEFAULT_IMAGE = "opencfd/openfoam-default:2406"

_T = TypeVar("_T")


@dataclass(frozen=True)
class ContainerRuntime:
    """How to invoke OpenFOAM.

    Attributes:
        image: Container image containing OpenFOAM.
        engine: ``docker`` or ``apptainer``.
        extra_args: Additional arguments passed to the container engine.
    """

    image: str = DEFAULT_IMAGE
    engine: str = "docker"
    extra_args: tuple[str, ...] = ()

    def command(self, case_dir: Path, script: str) -> list[str]:
        host = str(case_dir.resolve())
        # The OpenFOAM images use a login shell to source the environment, and
        # the login profile resets the working directory to $HOME. Re-entering
        # the bind-mounted case directory has to happen inside the script, not
        # only via the engine's working-directory flag.
        script = f"cd /case || exit 66\n{script}"
        if self.engine == "docker":
            return [
                "docker", "run", "--rm",
                "-v", f"{host}:/case",
                "-w", "/case",
                *self.extra_args,
                self.image,
                "bash", "-lc", script,
            ]
        if self.engine == "apptainer":
            return [
                "apptainer", "exec",
                "--bind", f"{host}:/case",
                "--pwd", "/case",
                *self.extra_args,
                self.image,
                "bash", "-lc", script,
            ]
        raise SolverError(f"unknown container engine {self.engine!r}")


@dataclass
class StepResult:
    """Outcome of one OpenFOAM utility invocation."""

    step: str
    returncode: int
    seconds: float
    log_path: Path

    @property
    def ok(self) -> bool:
        return self.returncode == 0


@dataclass
class MeshStats:
    """Parsed output of ``checkMesh``."""

    n_cells: int
    n_faces: int
    max_non_ortho: float
    max_skewness: float
    n_severely_non_ortho: int
    failed_checks: int
    patches: tuple[str, ...] = ()

    @property
    def acceptable(self) -> bool:
        return self.failed_checks == 0


def n_background_cells(spec: CaseSpec) -> int:
    """Cell count of the unrefined blockMesh background grid."""
    _, _, counts, _ = background_grid(spec)
    return counts[0] * counts[1] * counts[2]


def log_dir_for(case_dir: Path) -> Path:
    """Directory holding run logs.

    Deliberately a *sibling* of the case directory. Retrying a failed mesh
    rewrites the case with ``overwrite=True``, which removes the directory
    tree; logs kept inside it would delete exactly the evidence needed to
    diagnose the failure that triggered the retry.
    """
    return case_dir.parent / f"{case_dir.name}.logs"


def _run(runtime: ContainerRuntime, case_dir: Path, script: str, step: str) -> StepResult:
    """Run one shell script inside the container, tee-ing output to a log file."""
    log_dir = log_dir_for(case_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{step}.log"

    cmd = runtime.command(case_dir, script)
    start = time.monotonic()
    log.info("step start", extra={"step": step, "case_dir": str(case_dir)})
    with log_path.open("wb") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, check=False)
    elapsed = time.monotonic() - start

    result = StepResult(step, proc.returncode, elapsed, log_path)
    log.info(
        "step end",
        extra={
            "step": step,
            "returncode": proc.returncode,
            "seconds": round(elapsed, 1),
            "log": str(log_path),
        },
    )
    return result


def _tail(path: Path, lines: int = 40) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:  # pragma: no cover
        return "<log unavailable>"


def read_boundary_patches(case_dir: Path) -> tuple[str, ...]:
    """Read patch names from ``constant/polyMesh/boundary``.

    This is the authoritative record of what is in the mesh. Parsing checkMesh
    text for patch names is unreliable; the boundary file is not.
    """
    path = case_dir / "constant" / "polyMesh" / "boundary"
    if not path.is_file():
        return ()
    text = path.read_text(errors="replace")
    # Skip the FoamFile header block; only the entries after it are patches.
    body = text.split("// *", 1)[-1]
    # Entries look like:  <name>\n    {\n        type  wall;
    return tuple(
        m.group(1)
        for m in re.finditer(r"^\s{0,8}([A-Za-z_][\w.%:-]*)\s*$\n\s*\{", body, re.MULTILINE)
    )


def parse_check_mesh(log_path: Path) -> MeshStats:
    """Extract mesh quality metrics from a ``checkMesh`` log.

    Only the final ``Check mesh`` section is parsed. The combined log also
    contains blockMesh's own "cells:" line, and reading that instead reports the
    background cell count as though it were the finished mesh -- which makes an
    empty box look like a valid mesh.
    """
    full = log_path.read_text(errors="replace")
    marker = full.rfind("Check mesh")
    text = full[marker:] if marker != -1 else full

    def _first(pattern: str, cast: Callable[[str], _T], default: _T) -> _T:
        m = re.search(pattern, text)
        return cast(m.group(1)) if m else default

    n_cells = _first(r"cells:\s+(\d+)", int, 0)
    n_faces = _first(r"faces:\s+(\d+)", int, 0)
    max_non_ortho = _first(
        r"Mesh non-orthogonality Max:\s*([0-9.eE+-]+)", float, float("nan")
    )
    max_skew = _first(r"Max skewness = ([0-9.eE+-]+)", float, float("nan"))
    severe = _first(r"Number of severely non-orthogonal[^:]*:\s*(\d+)", int, 0)
    failed = len(re.findall(r"\*\*\*", text))

    return MeshStats(
        n_cells=n_cells,
        n_faces=n_faces,
        max_non_ortho=max_non_ortho,
        max_skewness=max_skew,
        n_severely_non_ortho=severe,
        failed_checks=failed,
    )


def _mesh_script(spec: CaseSpec) -> str:
    n = spec.n_processors
    par = f"mpirun --allow-run-as-root -np {n}" if n > 1 else ""
    snappy = (
        f"{par} snappyHexMesh -overwrite -parallel" if n > 1 else "snappyHexMesh -overwrite"
    )
    decomp = "decomposePar -force && " if n > 1 else ""
    recon = " && reconstructParMesh -constant -mergeTol 1e-6" if n > 1 else ""
    return (
        "set -o pipefail\n"
        "blockMesh 2>&1 | tail -40\n"
        f"surfaceFeatureExtract 2>&1 | tail -20\n"
        f"{decomp}"
        f"{snappy} 2>&1 | tail -80"
        f"{recon}\n"
        "checkMesh -constant 2>&1 | tail -80\n"
    )


def _relaxed(mesh: MeshSpec, attempt: int) -> MeshSpec:
    """Progressively relax mesh controls after a snappyHexMesh failure.

    Layers are the fragile part, so they are shed first; only then is surface
    refinement reduced. Every relaxation is logged and recorded in provenance,
    because a design meshed with fewer layers is not numerically comparable to
    one meshed with the full stack.
    """
    if attempt == 1:
        return replace(
            mesh,
            n_layers=max(1, mesh.n_layers - 1),
            min_thickness_relative=mesh.min_thickness_relative / 2.0,
        )
    if attempt == 2:
        return replace(mesh, n_layers=0, feature_angle_deg=mesh.feature_angle_deg + 15.0)
    return replace(
        mesh,
        n_layers=0,
        surface_level_max=max(mesh.surface_level_min, mesh.surface_level_max - 1),
        n_cells_between_levels=max(1, mesh.n_cells_between_levels - 1),
    )


def generate_mesh(
    case_dir: Path,
    spec: CaseSpec,
    runtime: ContainerRuntime,
    max_attempts: int = 3,
) -> tuple[MeshStats, CaseSpec, list[StepResult]]:
    """Mesh the case, retrying with relaxed controls on failure.

    Returns:
        ``(stats, effective_spec, steps)`` where ``effective_spec`` reflects any
        relaxation that was applied.

    Raises:
        MeshError: If every attempt fails, or the final mesh fails checkMesh.
    """
    steps: list[StepResult] = []
    current = spec
    last_reason = ""

    for attempt in range(max_attempts):
        if attempt:
            current = replace(spec, mesh=_relaxed(spec.mesh, attempt))
            log.warning(
                "retrying mesh with relaxed controls",
                extra={
                    "case": spec.name,
                    "attempt": attempt,
                    "reason": last_reason,
                    "n_layers": current.mesh.n_layers,
                    "surface_level_max": current.mesh.surface_level_max,
                },
            )
        # Written on every attempt, including the first: the case directory is a
        # pure function of the spec, so regenerating it is the only way to
        # guarantee the mesh that runs matches the spec that is recorded.
        write_case(case_dir, current, overwrite=True)

        result = _run(runtime, case_dir, _mesh_script(current), f"mesh_attempt{attempt}")
        steps.append(result)

        if not result.ok:
            last_reason = f"exit {result.returncode}"
            continue

        stats = parse_check_mesh(result.log_path)
        stats.patches = read_boundary_patches(case_dir)

        if stats.n_cells == 0:
            last_reason = "checkMesh reported zero cells"
            continue

        # snappyHexMesh can exit 0 having refined nothing -- for instance when
        # locationInMesh is rejected on some ranks. The result is the bare
        # background box, which passes every quality check precisely because
        # there is no body in it. Both guards below exist to catch that.
        body_patches = [p for p in stats.patches if p.startswith(current.body_patch_name)]
        if not body_patches:
            last_reason = (
                f"mesh contains no patch named {current.body_patch_name!r} "
                f"(patches present: {', '.join(stats.patches) or 'none'}); "
                "snappyHexMesh did not add the body"
            )
            log.error("mesh has no body patch", extra={"case": spec.name, "attempt": attempt,
                                                       "patches": list(stats.patches)})
            continue

        background_cells = n_background_cells(current)
        if stats.n_cells <= background_cells:
            last_reason = (
                f"mesh has {stats.n_cells} cells, no more than the "
                f"{background_cells}-cell background grid; no refinement happened"
            )
            continue

        if not stats.acceptable:
            last_reason = f"{stats.failed_checks} failed mesh checks"
            log.warning(
                "mesh quality check failed",
                extra={"case": spec.name, "attempt": attempt, "failed": stats.failed_checks},
            )
            continue

        log.info(
            "mesh ok",
            extra={
                "case": spec.name,
                "attempt": attempt,
                "cells": stats.n_cells,
                "max_non_ortho": stats.max_non_ortho,
                "max_skewness": stats.max_skewness,
                "relaxed": attempt > 0,
                "patches": list(stats.patches),
            },
        )
        return stats, current, steps

    raise MeshError(
        f"case {spec.name!r}: meshing failed after {max_attempts} attempts "
        f"(last reason: {last_reason}).\nTail of last log:\n{_tail(steps[-1].log_path)}"
    )


def _solve_script(spec: CaseSpec) -> str:
    n = spec.n_processors
    par = f"mpirun --allow-run-as-root -np {n}"
    app = spec.application
    init = (
        spec.transient.potential_flow_init
        if spec.transient is not None
        else spec.solver.potential_flow_init
    )
    lines = ["set -o pipefail"]
    if n > 1:
        lines.append("decomposePar -force -latestTime 2>&1 | tail -10")
        if init:
            lines.append(f"{par} potentialFoam -parallel -writephi 2>&1 | tail -20")
        lines.append(f"{par} {app} -parallel 2>&1 | tail -60")
        lines.append("reconstructPar -latestTime 2>&1 | tail -10")
    else:
        if init:
            lines.append("potentialFoam -writephi 2>&1 | tail -20")
        lines.append(f"{app} 2>&1 | tail -60")
    return "\n".join(lines) + "\n"


def solve(case_dir: Path, spec: CaseSpec, runtime: ContainerRuntime) -> StepResult:
    """Run potentialFoam (optional) then simpleFoam.

    Raises:
        SolverError: If the solver exits non-zero.
    """
    result = _run(runtime, case_dir, _solve_script(spec), "solve")
    if not result.ok:
        raise SolverError(
            f"case {spec.name!r}: simpleFoam exited {result.returncode}.\n"
            f"Tail of log:\n{_tail(result.log_path)}"
        )
    return result


def run_case(
    case_dir: Path,
    spec: CaseSpec,
    runtime: ContainerRuntime | None = None,
) -> tuple[MeshStats, CaseSpec, list[StepResult]]:
    """Write, mesh and solve a case end to end."""
    runtime = runtime or ContainerRuntime()
    stats, effective, steps = generate_mesh(case_dir, spec, runtime)
    steps.append(solve(case_dir, effective, runtime))
    return stats, effective, steps
