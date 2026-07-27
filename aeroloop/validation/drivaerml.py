"""DrivAerML reference-data access.

DrivAerML (Ashton et al., arXiv:2408.11969) is a public, CC-BY-SA dataset of 500
parametrically morphed DrivAer notchback variants solved with hybrid RANS-LES on
approximately 140 million cells. Each run ships its own time-averaged force and
moment coefficients, which is what makes it usable as reference data.

Only the small per-run metadata is fetched by default. The full dataset is about
31 TB; a single run's volume field alone is roughly 50 GB, and nothing in the
Phase-0 gate needs it.

Important caveat on comparability
---------------------------------
The reference coefficients come from a wall-modelled hybrid RANS-LES on a very
fine grid. Reproducing them with steady RANS is a comparison across turbulence
modelling approaches, not a like-for-like repeat. See
:data:`REFERENCE_METHOD_NOTE`.
"""

from __future__ import annotations

import csv
import re
import urllib.error
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from aeroloop.errors import ReferenceDataError
from aeroloop.logging_setup import get_logger

log = get_logger(__name__)

HF_BASE = "https://huggingface.co/datasets/neashton/drivaerml/resolve/main"

DATASET_CITATION = (
    "Ashton et al. (2024), 'DrivAerML: High-Fidelity Computational Fluid "
    "Dynamics Dataset for Road-Car External Aerodynamics', arXiv:2408.11969. "
    "Licence CC-BY-SA."
)

REFERENCE_METHOD_NOTE = (
    "DrivAerML reference coefficients are time-averaged hybrid RANS-LES (HRLES) "
    "results on ~140M-cell grids. A steady RANS k-omega SST pipeline is a "
    "different turbulence-modelling approach, so any offset against these values "
    "combines discretisation error, setup error AND turbulence-model error, and "
    "the three cannot be separated from the Cd value alone."
)

#: Runs missing from the published dataset.
KNOWN_MISSING_RUNS: frozenset[int] = frozenset()


@dataclass(frozen=True)
class DrivAerMLRun:
    """Reference data for one DrivAerML run."""

    run_id: int
    cd: float
    cl: float
    clf: float
    clr: float
    cs: float
    l_ref_m: float
    a_ref_m2: float
    cofr: tuple[float, float, float]
    #: Coefficients recomputed against the dataset's *constant* reference values
    #: rather than the per-geometry frontal area.
    cd_constref: float | None = None
    cl_constref: float | None = None

    @property
    def stl_url(self) -> str:
        return f"{HF_BASE}/run_{self.run_id}/drivaer_{self.run_id}.stl"


def _fetch(url: str, timeout: float = 60.0) -> str:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return str(response.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        raise ReferenceDataError(
            f"could not fetch DrivAerML reference data from {url}: {exc}"
        ) from exc


def _parse_single_row_csv(text: str, source: str) -> dict[str, float]:
    rows = list(csv.reader(line for line in text.splitlines() if line.strip()))
    if len(rows) < 2:
        raise ReferenceDataError(f"{source}: expected a header and one data row")
    header, values = rows[0], rows[1]
    if len(header) != len(values):
        raise ReferenceDataError(
            f"{source}: header has {len(header)} fields but the row has {len(values)}"
        )
    out: dict[str, float] = {}
    for key, raw in zip(header, values, strict=True):
        try:
            out[key.strip()] = float(raw)
        except ValueError:
            out[key.strip()] = float("nan")
    return out


_VEC_RE = re.compile(r"\(([-0-9.eE+]+)\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)\)")


def _parse_geo_ref(text: str, source: str) -> tuple[float, float, tuple[float, float, float]]:
    """Parse ``geo_ref_i.csv``: lRef, aRef and the moment centre.

    The moment centre is a parenthesised vector, so this file cannot be read
    with a plain CSV split.
    """
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        raise ReferenceDataError(f"{source}: expected a header and one data row")
    header = [h.strip() for h in lines[0].split(",")]
    row = lines[1]

    vec_match = _VEC_RE.search(row)
    if vec_match is None:
        raise ReferenceDataError(f"{source}: no parenthesised moment centre found")
    cofr = (
        float(vec_match.group(1)),
        float(vec_match.group(2)),
        float(vec_match.group(3)),
    )
    scalars = [tok for tok in row[: vec_match.start()].split(",") if tok.strip()]
    try:
        l_ref = float(scalars[header.index("lRef")])
        a_ref = float(scalars[header.index("aRef")])
    except (ValueError, IndexError) as exc:
        raise ReferenceDataError(
            f"{source}: could not read lRef/aRef from {scalars!r}"
        ) from exc
    return l_ref, a_ref, cofr


def fetch_run(run_id: int, cache_dir: Path, timeout: float = 60.0) -> DrivAerMLRun:
    """Fetch (and cache) the reference coefficients for one DrivAerML run.

    Args:
        run_id: Run index, 1-500.
        cache_dir: Directory used to cache the raw CSV files.
        timeout: Per-request timeout in seconds.

    Raises:
        ReferenceDataError: If the data cannot be retrieved or parsed.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    def _cached(name: str) -> str:
        local = cache_dir / name
        if local.is_file():
            return local.read_text()
        text = _fetch(f"{HF_BASE}/run_{run_id}/{name}", timeout)
        local.write_text(text)
        return text

    forces = _parse_single_row_csv(
        _cached(f"force_mom_{run_id}.csv"), f"force_mom_{run_id}.csv"
    )
    try:
        constref = _parse_single_row_csv(
            _cached(f"force_mom_constref_{run_id}.csv"),
            f"force_mom_constref_{run_id}.csv",
        )
    except ReferenceDataError:
        constref = {}
    l_ref, a_ref, cofr = _parse_geo_ref(_cached(f"geo_ref_{run_id}.csv"), f"geo_ref_{run_id}.csv")

    run = DrivAerMLRun(
        run_id=run_id,
        cd=forces["Cd"],
        cl=forces["Cl"],
        clf=forces.get("Clf", float("nan")),
        clr=forces.get("Clr", float("nan")),
        cs=forces.get("Cs", float("nan")),
        l_ref_m=l_ref,
        a_ref_m2=a_ref,
        cofr=cofr,
        cd_constref=constref.get("Cd"),
        cl_constref=constref.get("Cl"),
    )
    log.info(
        "drivaerml reference fetched",
        extra={
            "run_id": run_id,
            "cd": run.cd,
            "cl": run.cl,
            "a_ref_m2": run.a_ref_m2,
            "l_ref_m": run.l_ref_m,
        },
    )
    return run


def fetch_runs(
    run_ids: Iterable[int], cache_dir: Path, timeout: float = 60.0
) -> list[DrivAerMLRun]:
    """Fetch several runs, failing loudly on the first that cannot be read."""
    return [fetch_run(rid, cache_dir, timeout) for rid in run_ids]


def download_stl(run_id: int, dest_dir: Path, timeout: float = 600.0) -> Path:
    """Download one run's geometry (roughly 135 MB).

    Returns:
        Path to the downloaded STL.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"drivaer_{run_id}.stl"
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    url = f"{HF_BASE}/run_{run_id}/drivaer_{run_id}.stl"
    tmp = dest.with_suffix(".stl.part")
    try:
        urllib.request.urlretrieve(url, tmp)  # noqa: S310 - fixed https host
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        tmp.unlink(missing_ok=True)
        raise ReferenceDataError(f"could not download {url}: {exc}") from exc
    tmp.replace(dest)
    log.info(
        "drivaerml stl downloaded",
        extra={"run_id": run_id, "path": str(dest), "bytes": dest.stat().st_size},
    )
    return dest
