import csv
import html
import json
from pathlib import Path

from router_bench.style import BAD, CSS, GOOD, MID, bar, tiles


def color(value: float) -> str:
    return GOOD if value >= 0.85 else MID if value >= 0.6 else BAD


def good_of(block: dict, kind: str) -> float | None:
    """One number where higher is better for both data kinds"""
    if kind == "crops":
        return None if block.get("cer") is None else 1 - block["cer"]
    return block.get("f1")


def bars(summary: dict) -> str:
    kind, label = summary["data"], "Letters right" if summary["data"] == "crops" else "Words found F1"
    parts = [("All", summary)] + [(k, v) for k, v in summary.items() if isinstance(v, dict) and "rows" in v]
    out = ""
    for name, block in parts:
        value = good_of(block, kind)
        if value is not None:
            out += bar(f"{label} {name}", value, color(value), f"{round(value * 100)}%")
    return out


def report_html(summary: dict) -> str:
    items = [("Rows", summary["rows"]), ("Empty", summary["empty"]), ("Errors", summary["errors"]),
             ("p50 ms", summary["p50_ms"]), ("p95 ms", summary["p95_ms"]),
             ("Weights GB", summary.get("weights_gb") or "-")]
    return (f'{CSS}<div class="rb"><div class="head"><div class="name">{summary["run"]}</div>'
            f'<div class="pill stop">Results</div></div>{bars(summary)}{tiles(items)}</div>')


def worst_html(summary: dict, count: int) -> str:
    with open(Path(summary["folder"]) / "results.csv", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    key = "cer" if summary["data"] == "crops" else "f1"
    rows.sort(key=lambda r: float(r[key]), reverse=key == "cer")
    cells = "".join(f"<tr><td>{r['id']}</td><td dir='auto'>{html.escape(r['reference'])}</td>"
                    f"<td dir='auto'>{html.escape(r['output'] or r['error'])}</td><td>{r[key]}</td></tr>"
                    for r in rows[:count])
    return (f'{CSS}<div class="rb"><div class="name">Hardest photos</div><table><tr><th>id</th>'
            f"<th>right text</th><th>model read</th><th>{key}</th></tr>{cells}</table></div>")


def compare_html(root: Path, kind: str) -> str:
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(root).glob("*/summary.json"))]
    blocks = "".join(f'<div class="name" style="margin-top:14px">{s["run"]}</div>{bars(s)}'
                     + tiles([("p95 ms", s["p95_ms"]), ("Empty", s["empty"])])
                     for s in runs if s.get("data") == kind)
    return f'{CSS}<div class="rb">{blocks or "<div class=name>No runs yet</div>"}</div>'
