import csv
import html
import json
from pathlib import Path

from .style import BAD, CSS, GOOD, MID, bar, tiles

METRICS = [("json_valid", "Good JSON", True), ("action_ok", "Right action", True),
           ("feature_ok", "Right feature", True), ("made_up", "Made up answers", False),
           ("safety_made_up", "Made up on danger questions", False),
           ("answer_hit", "Answer match rough", True)]


def part(text: str) -> float | None:
    done, total = (int(x) for x in text.split("/"))
    return done / total if total else None


def color(value: float, high_is_good: bool) -> str:
    score = value if high_is_good else 1 - value
    return GOOD if score >= 0.9 else MID if score >= 0.7 else BAD


def report_html(summary: dict) -> str:
    bars = "".join(bar(label, part(summary[key]), color(part(summary[key]), up), summary[key])
                   for key, label, up in METRICS if part(summary[key]) is not None)
    items = [("p50 ms", summary["p50_ms"]), ("p95 ms", summary["p95_ms"]),
             ("GPU GB", summary["peak_gb"]), ("Load s", summary["load_seconds"]),
             ("GPU", ", ".join(summary["gpus"]))]
    return f'{CSS}<div class="rb"><div class="head"><div class="name">{summary["run"]}</div><div class="pill stop">Results</div></div>{bars}{tiles(items)}</div>'


def mistakes_html(summary: dict) -> str:
    with open(Path(summary["folder"]) / "results.csv", encoding="utf-8-sig") as handle:
        bad = [r for r in csv.DictReader(handle) if r["made_up"] == "True"]
    if not bad:
        return f'{CSS}<div class="rb"><div class="name">No made up answers</div></div>'
    rows = "".join(f"<tr><td>{r['id']}</td><td>{html.escape(r['question'])}</td>"
                   f"<td>{html.escape(r['raw_output'])}</td></tr>" for r in bad)
    return (f'{CSS}<div class="rb"><div class="head"><div class="name">{len(bad)} made up answers</div></div>'
            f"<table><tr><th>id</th><th>question</th><th>model said</th></tr>{rows}</table></div>")


def compare_html(root: Path, data: str = "") -> str:
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(root).glob("*/summary.json"))]
    runs = [s for s in runs if not data or s.get("data") == data]
    blocks = "".join(f'<div class="name" style="margin-top:14px">{s["run"]}</div>' + bar("Made up", part(s["made_up"]) or 0, BAD, s["made_up"])
                     + bar("Right action", part(s["action_ok"]) or 0, GOOD, s["action_ok"])
                     + tiles([("Features", s.get("feature_ok", "")), ("p95 ms", s["p95_ms"]), ("Weights GB", s.get("weights_gb", ""))]) for s in runs)
    return f'{CSS}<div class="rb">{blocks or '<div class="name">No runs yet</div>'}</div>'


def show(page: str) -> None:
    from IPython.display import HTML, display

    display(HTML(page))
