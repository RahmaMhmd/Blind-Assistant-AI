import csv
import json
from pathlib import Path

import numpy as np

from src.training.intent_outputs import REPORT_FILE, RESULT_FILE, write_predictions

ERRORS_FILE = "errors.csv"
WORST = 20
CLAIMED_FILE = Path(__file__).with_name("claimed.json")
P50, P95 = 50, 95


def percentiles(values: list[float]) -> dict:
    clean = [v for v in values if v is not None]
    if not clean:
        return {"p50": None, "p95": None, "n": 0}
    return {"p50": float(np.percentile(clean, P50)), "p95": float(np.percentile(clean, P95)), "n": len(clean)}


def claimed_for(model: str) -> dict:
    return json.loads(CLAIMED_FILE.read_text(encoding="utf-8")).get(model, {"wer_percent": None, "source": "none"})


def _fmt(value) -> str:
    return "NOT EVALUATED" if value is None else f"{value:.4f}"


def write_not_run(folder: Path, card: dict, reason: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / REPORT_FILE).write_text(f"NOT RUN: {reason}\n\nmodel {card['model']} on {card['machine']}\n", encoding="utf-8")


def write_run(folder: Path, result: dict, rows: list[dict], clip_wer: list[float], condition: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / RESULT_FILE).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    claim = result["claimed"]["wer_percent"]
    lines = ["| metric | measured | 95% CI | claimed |", "|---|---|---|---|"]
    for name, entry in result["metrics"].items():
        if "detail" in entry:
            d = entry["detail"]
            lines.append(f"| {name} | p50 {_fmt(d['p50'])} p95 {_fmt(d['p95'])} (n={d['n']}) | | |")
            continue
        ci = entry.get("ci")
        span = f"{_fmt(ci[0])} to {_fmt(ci[1])}" if ci else "NOT EVALUATED"
        lines.append(f"| {name} | {_fmt(entry['value'])} | {span} | {claim if name == 'wer' else ''} |")
    (folder / REPORT_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    worst = sorted(zip(clip_wer, rows), key=lambda pair: -pair[0])[:WORST]
    with (folder / ERRORS_FILE).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "clip_wer", "reference", "hypothesis"])
        writer.writerows([r["id"], f"{w:.4f}", r["reference"], r["hypothesis"]] for w, r in worst)
    write_predictions(Path("predictions") / f"{result['card']['model']}_{result['card']['testset']}.jsonl", [
        {"id": r["id"], "pred": r["hypothesis"], "confidence": None,
         "latency_ms": (r["model_s"] if r["model_s"] is not None else r["wall_s"]) * 1000, "condition": condition}
        for r in rows])
