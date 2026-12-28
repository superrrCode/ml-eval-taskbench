"""Writes results JSON, a self-contained HTML scorecard and a PNG chart."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]  # categorical slots 1-3, 7


def write_json(suite: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(suite, indent=2))


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def _badge(passed: bool) -> str:
    return '<span class="badge pass">PASS</span>' if passed else '<span class="badge fail">FAIL</span>'


CSS = """
.sc { color-scheme: light; --bg:#ffffff; --fg:#191919; --muted:#666666; --line:#e2e2e2; --soft:#f6f6f6;
      --ok:#006c10; --okbg:#e3f5e6; --bad:#b3261e; --badbg:#fbe4e4; }
@media (prefers-color-scheme: dark) {
  .sc { color-scheme: dark; --bg:#191919; --fg:#efefef; --muted:#9c9c9c; --line:#333; --soft:#222;
        --ok:#53c556; --okbg:#12301a; --bad:#eb6263; --badbg:#3a1818; }
}
body { margin:0; }
.sc { background:var(--bg); color:var(--fg); font:14px/1.45 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      padding:28px 32px 48px; max-width:1100px; margin:0 auto; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:16px; margin:28px 0 6px; }
.sub { color:var(--muted); margin:0 0 18px; }
table { border-collapse:collapse; width:100%; margin:8px 0 4px; }
th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); vertical-align:top; }
th { font-weight:600; color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.03em; }
td.num { font-variant-numeric: tabular-nums; white-space:nowrap; }
.badge { display:inline-block; font-size:11px; font-weight:700; padding:1px 7px; border-radius:9px; }
.badge.pass { color:var(--ok); background:var(--okbg); } .badge.fail { color:var(--bad); background:var(--badbg); }
.task { border:1px solid var(--line); border-radius:8px; padding:12px 16px; margin:14px 0; }
.task .meta { color:var(--muted); font-size:13px; margin:2px 0 8px; }
.checks td { font-size:13px; } .crit { color:var(--muted); font-size:11px; }
.err { color:var(--bad); font-size:13px; }
code { background:var(--soft); padding:1px 4px; border-radius:4px; font-size:12px; }
"""


def render_html(suites: list[dict[str, Any]], tasks_meta: dict[str, dict[str, str]]) -> str:
    esc = html.escape
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><title>TaskBench scorecard</title><style>{CSS}</style></head>",
             "<body><div class='sc'>",
             "<h1>ML Eval TaskBench scorecard</h1>",
             f"<p class='sub'>{len(suites)} solver run(s) &middot; {len(suites[0]['results']) if suites else 0} tasks</p>",
             "<table><tr><th>Solver</th><th>Tasks passed</th><th>Mean score</th><th>Wall time</th><th>Run started (UTC)</th></tr>"]
    for s in suites:
        parts.append(
            f"<tr><td><b>{esc(s['solver'])}</b></td><td class='num'>{s['tasks_passed']} / {s['tasks_total']}</td>"
            f"<td class='num'>{s['mean_score']:.2f}</td><td class='num'>{s['seconds']:.1f}s</td><td>{esc(s['started_at'])}</td></tr>"
        )
    parts.append("</table>")

    task_ids = [r["task_id"] for r in suites[0]["results"]] if suites else []
    for tid in task_ids:
        meta = tasks_meta.get(tid, {})
        parts.append(f"<div class='task'><h2>{esc(tid)} &mdash; {esc(meta.get('title', ''))}</h2>")
        if meta:
            parts.append(f"<div class='meta'><b>Hidden flaw:</b> {esc(meta['flaw'])}<br><b>Detection:</b> {esc(meta['detection'])}</div>")
        for s in suites:
            r = next(x for x in s["results"] if x["task_id"] == tid)
            parts.append(f"<p>{_badge(r['passed'])} <b>{esc(s['solver'])}</b> &middot; score {r['score']:.2f} &middot; {r['seconds']:.1f}s</p>")
            if r["error"]:
                parts.append(f"<p class='err'>{esc(r['error'])}</p>")
            parts.append("<table class='checks'><tr><th>Check</th><th></th><th>Detail</th></tr>")
            for c in r["checks"]:
                crit = "" if c["critical"] else " <span class='crit'>(hint)</span>"
                parts.append(f"<tr><td><code>{esc(c['name'])}</code>{crit}</td><td>{_badge(c['passed'])}</td><td>{esc(c['detail'])}</td></tr>")
            parts.append("</table>")
        parts.append("</div>")
    parts.append("</div></body></html>")
    return "\n".join(parts)


def write_html(suites: list[dict[str, Any]], tasks_meta: dict[str, dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(suites, tasks_meta))


def write_chart(suites: list[dict[str, Any]], path: Path) -> None:
    """Horizontal grouped bars: score per task per solver, PASS/FAIL labelled on each bar."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    task_ids = [r["task_id"] for r in suites[0]["results"]]
    n_s = len(suites)
    height = 0.8 / n_s
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(task_ids) + 1.6), dpi=150)
    for i, s in enumerate(suites):
        color = SERIES[i % len(SERIES)]
        for j, tid in enumerate(task_ids):
            r = next(x for x in s["results"] if x["task_id"] == tid)
            y = j + (i - (n_s - 1) / 2) * height
            label = f"{s['solver']} ({s['tasks_passed']}/{s['tasks_total']} passed)" if j == 0 else None
            ax.barh(y, r["score"], height=height * 0.9, color=color, label=label)
            tag = "PASS" if r["passed"] else "FAIL"
            ax.text(r["score"] + 0.01, y, f"{tag}  {r['score']:.2f}", va="center", fontsize=8, color="#191919")
    ax.set_yticks(range(len(task_ids)))
    ax.set_yticklabels(task_ids, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.18)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Grader score (share of checks passed)", fontsize=9, color="#666666")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e2e2e2", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("ML Eval TaskBench: grader score per task", fontsize=11, loc="left", color="#191919", pad=34)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=min(n_s, 2), fontsize=8, frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
