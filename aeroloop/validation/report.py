"""HTML validation report generation.

The report is the deliverable of Phase 0. It is written to be read by someone
deciding whether to trust the pipeline, so it leads with the verdict and the
reasons the verdict is what it is, and it never presents a number without its
provenance and its caveats.
"""

from __future__ import annotations

import base64
import datetime as dt
import html
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from aeroloop.logging_setup import get_logger  # noqa: E402
from aeroloop.validation.campaign import CaseOutcome, CaseState, GateOutcome  # noqa: E402
from aeroloop.validation.gci import GciResult  # noqa: E402

log = get_logger(__name__)

_CSS = """
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body {
  margin: 0; padding: 2rem 1.25rem 4rem;
  font: 15px/1.6 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  color: #14181d; background: #f7f8fa;
}
main { max-width: 1080px; margin: 0 auto; }
h1 { font-size: 1.7rem; margin: 0 0 .25rem; letter-spacing: -.01em; }
h2 { font-size: 1.15rem; margin: 2.5rem 0 .75rem; padding-bottom: .4rem;
     border-bottom: 1px solid #dfe3e8; letter-spacing: -.01em; }
h3 { font-size: .98rem; margin: 1.5rem 0 .5rem; }
p, li { margin: .4rem 0; }
.sub { color: #5b6672; font-size: .9rem; margin-bottom: 1.5rem; }
.verdict { border-radius: 10px; padding: 1.1rem 1.25rem; margin: 1rem 0 1.5rem;
           border: 1px solid; }
.verdict h2 { border: 0; margin: 0 0 .35rem; font-size: 1.25rem; }
.pass { background: #e7f6ec; border-color: #9bd3ae; color: #14532d; }
.fail { background: #fdecec; border-color: #f0a9a9; color: #6b1d1d; }
.badge { display: inline-block; padding: .12rem .5rem; border-radius: 999px;
         font-size: .74rem; font-weight: 600; letter-spacing: .02em; }
.b-scored { background: #d8f0e0; color: #14532d; }
.b-not_run { background: #e6e8eb; color: #444c55; }
.b-unconverged { background: #fde2c8; color: #7a3d00; }
.b-no_reference { background: #fbe3a2; color: #6b4e00; }
.b-ok { background: #d8f0e0; color: #14532d; }
.b-bad { background: #f9d3d3; color: #6b1d1d; }
table { width: 100%; border-collapse: collapse; margin: .6rem 0 1rem; font-size: .87rem;
        background: #fff; border: 1px solid #e2e6ea; border-radius: 8px; overflow: hidden; }
th, td { padding: .5rem .6rem; text-align: right; border-bottom: 1px solid #eef1f4;
         white-space: nowrap; }
th:first-child, td:first-child, th.l, td.l { text-align: left; }
thead th { background: #f0f2f5; font-weight: 600; font-size: .78rem;
           text-transform: uppercase; letter-spacing: .03em; color: #47515c; }
tbody tr:last-child td { border-bottom: 0; }
.scroll { overflow-x: auto; }
.note { background: #fff; border: 1px solid #e2e6ea; border-left: 3px solid #b8c0c8;
        border-radius: 6px; padding: .7rem .9rem; margin: .5rem 0; font-size: .89rem; }
.blocking { border-left-color: #d05252; }
ul.reasons { margin: .4rem 0 0; padding-left: 1.2rem; }
ul.reasons li { margin: .3rem 0; }
code, .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .85em; }
img { max-width: 100%; height: auto; display: block; margin: .5rem 0;
      background: #fff; border: 1px solid #e2e6ea; border-radius: 8px; }
dl.meta { display: grid; grid-template-columns: max-content 1fr; gap: .3rem 1rem;
          font-size: .87rem; background: #fff; border: 1px solid #e2e6ea;
          border-radius: 8px; padding: .9rem 1rem; }
dl.meta dt { color: #5b6672; }
dl.meta dd { margin: 0; }
.small { font-size: .82rem; color: #5b6672; }
@media (prefers-color-scheme: dark) {
  body { background: #14171b; color: #e6e9ec; }
  h2 { border-color: #2b3138; }
  table { background: #1b1f24; border-color: #2b3138; }
  thead th { background: #232830; color: #a8b2bd; }
  th, td { border-color: #262c33; }
  .note, dl.meta, img { background: #1b1f24; border-color: #2b3138; }
  .sub, dl.meta dt, .small { color: #9aa5b1; }
  .pass { background: #10281a; border-color: #2f6b45; color: #b9e8c9; }
  .fail { background: #2a1414; border-color: #7a3030; color: #f2c2c2; }
  .b-scored, .b-ok { background: #1d3a28; color: #b9e8c9; }
  .b-not_run { background: #2a2f36; color: #b7c0ca; }
  .b-unconverged { background: #3d2a12; color: #f2cfa0; }
  .b-no_reference { background: #3a3212; color: #ecdca0; }
  .b-bad { background: #3d1c1c; color: #f2b8b8; }
}
"""


def _esc(value: object) -> str:
    return html.escape(str(value))


def _num(value: float | None, spec: str = ".4f", dash: str = "&mdash;") -> str:
    if value is None:
        return dash
    try:
        if value != value:  # NaN
            return dash
        return format(value, spec)
    except (TypeError, ValueError):
        return dash


def _state_badge(state: CaseState) -> str:
    return (
        f'<span class="badge b-{state.value.lower()}">{_esc(state.value)}</span>'
    )


def _tolerance_badge(within: bool | None) -> str:
    if within is None:
        return "&mdash;"
    cls = "b-ok" if within else "b-bad"
    text = "within" if within else "outside"
    return f'<span class="badge {cls}">{text}</span>'


def _plot_grid_convergence(key: str, result: GciResult) -> str:
    """Return a base64 <img> of Cd versus representative cell size."""
    fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=140)
    h = list(result.h)
    values = list(result.values)
    ax.plot(h, values, "o-", color="#2f6fb5", label="computed Cd", zorder=3)
    if result.extrapolated_value == result.extrapolated_value:  # not NaN
        ax.axhline(
            result.extrapolated_value,
            color="#c04a4a",
            ls="--",
            lw=1.3,
            label=f"Richardson h→0: {result.extrapolated_value:.4f}",
        )
    for x, y, name in zip(h, values, ("fine", "medium", "coarse"), strict=True):
        ax.annotate(f" {name}", (x, y), fontsize=8, color="#5b6672",
                    va="center", ha="left")
    ax.set_xlabel("representative cell size h  [m]")
    ax.set_ylabel("Cd")
    ax.set_title(f"Grid convergence, Ahmed {key}", fontsize=10)
    ax.grid(alpha=.25)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode()
    return f'<img alt="Grid convergence for {_esc(key)}" src="data:image/png;base64,{encoded}">'


def _plot_cd_comparison(cases: list[CaseOutcome]) -> str | None:
    """Bar chart of computed vs reference Cd for scored cases."""
    scored = [c for c in cases if c.cd is not None and c.reference_value]
    if not scored:
        return None

    labels = [c.name.replace("ahmed_", "").replace("drivaerml_", "") for c in scored]
    computed = [float(c.cd) for c in scored if c.cd is not None]
    reference = [float(c.reference_value) for c in scored if c.reference_value is not None]
    x = range(len(scored))
    width = 0.38

    fig, ax = plt.subplots(figsize=(max(6.0, 1.05 * len(scored)), 3.5), dpi=140)
    ax.bar([i - width / 2 for i in x], computed, width, label="aeroloop", color="#2f6fb5")
    ax.bar([i + width / 2 for i in x], reference, width, label="reference", color="#9aa5b1")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Cd")
    ax.set_title("Computed vs reference drag coefficient", fontsize=10)
    ax.grid(axis="y", alpha=.25)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return (
        '<img alt="Computed versus reference drag coefficient" '
        f'src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'
    )


def _ahmed_table(cases: list[CaseOutcome]) -> str:
    body = []
    for c in cases:
        cells = f"{c.n_cells:,}" if c.n_cells else "&mdash;"
        yplus = (
            f"{_num(c.yplus_mean, '.0f')} ({_num(c.yplus_min, '.0f')}&ndash;{_num(c.yplus_max, '.0f')})"
            if c.yplus_mean is not None
            else "&mdash;"
        )
        body.append(
            "<tr>"
            f'<td class="l">{_state_badge(c.state)}</td>'
            f'<td class="l mono">{_esc(c.name)}</td>'
            f"<td>{cells}</td>"
            f"<td>{yplus}</td>"
            f"<td>{_num(c.max_non_ortho, '.1f')}</td>"
            f"<td>{_num(c.cd)}</td>"
            f"<td>{_num(c.cl, '+.4f')}</td>"
            f"<td>{_num(c.reference_value)}</td>"
            f"<td>{_num(c.error_percent, '+.2f')}%</td>"
            f'<td class="l">{_tolerance_badge(c.within_tolerance)}</td>'
            "</tr>"
        )
    return (
        '<div class="scroll"><table><thead><tr>'
        '<th class="l">state</th><th class="l">case</th><th>cells</th>'
        "<th>y+ mean (min&ndash;max)</th><th>max&nbsp;non&#8209;orth</th>"
        "<th>Cd</th><th>Cl</th><th>Cd ref</th><th>error</th>"
        '<th class="l">tol</th>'
        "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"
    )


def _drivaerml_table(cases: list[CaseOutcome]) -> str:
    body = []
    for c in cases:
        body.append(
            "<tr>"
            f'<td class="l">{_state_badge(c.state)}</td>'
            f'<td class="l mono">{_esc(c.name)}</td>'
            f"<td>{_num(c.reference_value)}</td>"
            f"<td>{_num(c.cd)}</td>"
            f"<td>{_num(c.error_percent, '+.2f')}%</td>"
            f'<td class="l">{_tolerance_badge(c.within_tolerance)}</td>'
            "</tr>"
        )
    return (
        '<div class="scroll"><table><thead><tr>'
        '<th class="l">state</th><th class="l">run</th><th>Cd reference</th>'
        "<th>Cd aeroloop</th><th>error</th>"
        '<th class="l">tol</th>'
        "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"
    )


def _gci_section(gci: dict[str, GciResult]) -> str:
    if not gci:
        return (
            '<div class="note">No grid-convergence study could be computed: a '
            "three-grid set of converged solutions is required.</div>"
        )
    parts = []
    for key, r in gci.items():
        notes = "".join(f"<li>{_esc(n)}</li>" for n in r.notes)
        parts.append(
            f"<h3>Ahmed {_esc(key)}</h3>"
            + _plot_grid_convergence(key, r)
            + '<div class="scroll"><table><thead><tr>'
            '<th class="l">quantity</th><th>value</th></tr></thead><tbody>'
            f'<tr><td class="l">convergence type</td><td>{_esc(r.kind.value)}</td></tr>'
            f'<tr><td class="l">refinement ratios r21 / r32</td>'
            f"<td>{_num(r.r21, '.3f')} / {_num(r.r32, '.3f')}</td></tr>"
            f'<tr><td class="l">apparent order p</td><td>{_num(r.apparent_order, ".3f")}</td></tr>'
            f'<tr><td class="l">Richardson extrapolated Cd (h&rarr;0)</td>'
            f"<td>{_num(r.extrapolated_value)}</td></tr>"
            f'<tr><td class="l">GCI, finest grid</td>'
            f"<td>{_num(r.gci_fine_percent, '.2f')}%</td></tr>"
            f'<tr><td class="l">GCI, medium grid</td>'
            f"<td>{_num(r.gci_medium_percent, '.2f')}%</td></tr>"
            f'<tr><td class="l">asymptotic ratio (target 1.0)</td>'
            f"<td>{_num(r.asymptotic_ratio, '.3f')}</td></tr>"
            f'<tr><td class="l">estimate reliable</td><td>{"yes" if r.reliable else "no"}</td></tr>'
            "</tbody></table></div>"
            + (f'<div class="note"><ul class="reasons">{notes}</ul></div>' if notes else "")
        )
    return "".join(parts)


def render(outcome: GateOutcome, generated_at: dt.datetime | None = None) -> str:
    """Render the validation report to an HTML string."""
    stamp = (generated_at or dt.datetime.now(dt.UTC)).strftime(
        "%Y-%m-%d %H:%M UTC"
    )
    verdict_class = "pass" if outcome.passed else "fail"
    verdict_text = "GATE PASSED" if outcome.passed else "GATE FAILED"
    lede = (
        "The CFD setup reproduces every required reference case inside tolerance. "
        "Optimization runs are unblocked."
        if outcome.passed
        else "Optimization is blocked. The reasons below must be resolved and the "
        "gate re-run before any optimization campaign can execute."
    )

    blocking = "".join(f"<li>{_esc(r)}</li>" for r in outcome.blocking_reasons)
    blocking_html = (
        f'<div class="note blocking"><strong>Blocking findings</strong>'
        f'<ul class="reasons">{blocking}</ul></div>'
        if blocking
        else ""
    )
    caveats = "".join(f"<li>{_esc(c)}</li>" for c in outcome.caveats)

    comparison = _plot_cd_comparison([*outcome.ahmed, *outcome.drivaerml]) or ""

    ref_rows = []
    seen: set[str] = set()
    for case in [*outcome.ahmed, *outcome.drivaerml]:
        if case.reference_source and case.reference_source not in seen:
            seen.add(case.reference_source)
            ref_rows.append(
                "<tr>"
                f'<td class="l">{_esc(case.family)}</td>'
                f'<td class="l">{_esc(case.reference_status or "&mdash;")}</td>'
                f'<td class="l">{_esc(case.reference_source)}</td>'
                "</tr>"
            )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>aeroloop &mdash; Phase 0 validation report</title>
<style>{_CSS}</style></head>
<body><main>
<h1>aeroloop &mdash; Phase&nbsp;0 validation report</h1>
<p class="sub">Generated {_esc(stamp)}</p>

<div class="verdict {verdict_class}">
  <h2>{verdict_text}</h2>
  <p>{_esc(lede)}</p>
</div>
{blocking_html}

<h2>Provenance</h2>
<dl class="meta">
  <dt>code version</dt><dd class="mono">{_esc(outcome.code_version)}</dd>
  <dt>solver</dt><dd class="mono">{_esc(outcome.solver_version)}</dd>
  <dt>gate config hash</dt><dd class="mono">{_esc(outcome.config_hash)}</dd>
  <dt>Cd tolerance</dt><dd>&plusmn;{_esc(outcome.criteria.max_cd_error_percent)}%</dd>
  <dt>y+ band</dt><dd>{_esc(outcome.criteria.yplus_band[0])}&ndash;{_esc(outcome.criteria.yplus_band[1])}</dd>
  <dt>GCI limit</dt><dd>{_esc(outcome.criteria.max_gci_percent)}%</dd>
</dl>

<h2>Ahmed body</h2>
<p class="small">Half model, stationary no-slip floor, k&#8209;&omega;&nbsp;SST with wall
functions, steady <code>simpleFoam</code>. Coefficients are doubled to account for the
symmetry plane and normalised by the full frontal area 0.112&nbsp;m&sup2;.</p>
{_ahmed_table(outcome.ahmed)}

<h2>Grid convergence (Richardson / GCI)</h2>
<p class="small">Procedure of ASME&nbsp;V&amp;V&nbsp;20&#8209;2009 / Celik et&nbsp;al. (2008).
Only the background cell size is varied; all snappyHexMesh refinement levels are held
fixed so that every cell size scales by one constant ratio.</p>
{_gci_section(outcome.gci)}

<h2>DrivAerML</h2>
<p class="small">Reference coefficients are the dataset's own time&#8209;averaged values.
A case is only scored once the same geometry has been solved with this pipeline.</p>
{_drivaerml_table(outcome.drivaerml)}

{f'<h2>Computed vs reference</h2>{comparison}' if comparison else ''}

<h2>Reference data provenance</h2>
<div class="scroll"><table><thead><tr>
<th class="l">family</th><th class="l">status</th><th class="l">source</th>
</tr></thead><tbody>{''.join(ref_rows)}</tbody></table></div>

<h2>Caveats and known deviations</h2>
<div class="note"><ul class="reasons">{caveats}</ul></div>

</main></body></html>
"""


def write(outcome: GateOutcome, path: Path) -> Path:
    """Render and write the report."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(outcome), encoding="utf-8")
    log.info(
        "validation report written",
        extra={"path": str(path), "status": outcome.status},
    )
    return path
