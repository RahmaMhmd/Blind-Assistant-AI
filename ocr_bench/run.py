import csv
import json
import statistics
from pathlib import Path

from .metrics import cer, wer, word_scores
from .readers import timed


def score(item, text: str) -> dict:
    if item.kind == "crops":
        return {"cer": round(cer(item.text, text), 4), "wer": round(wer(item.text, text), 4)}
    return {k: round(v, 4) for k, v in word_scores(item.text, text).items()}


def mean(rows: list[dict], key: str) -> float | None:
    values = [r[key] for r in rows if key in r]
    return round(statistics.fmean(values), 4) if values else None


def summarize(rows: list[dict], kind: str) -> dict:
    keys = ["cer", "wer"] if kind == "crops" else ["f1", "precision", "recall"]
    ms = sorted(r["latency_ms"] for r in rows) or [0]
    out = {"rows": len(rows), "empty": sum(not r["output"] for r in rows),
           "errors": sum(bool(r["error"]) for r in rows),
           "p50_ms": round(ms[len(ms) // 2]), "p95_ms": round(ms[min(len(ms) - 1, int(len(ms) * 0.95))])}
    for language in sorted({r["language"] for r in rows}):
        part = [r for r in rows if r["language"] == language]
        out[language] = {k: mean(part, k) for k in keys} | {"rows": len(part)}
    return out | {k: mean(rows, k) for k in keys}


def run_ocr(name: str, model: str, reader, items: list, out_root: Path, extra: dict, on_row=None,
            warmup: int = 1) -> dict:
    folder = Path(out_root) / name
    if folder.exists():
        raise FileExistsError(f"{name} already exists so pick a new run name")
    for item in items[:warmup]:
        timed(reader, item.image)
    rows = []
    for index, item in enumerate(items, 1):
        text, ms, error = timed(reader, item.image)
        row = {"id": item.id, "source": item.source, "language": item.language, "reference": item.text,
               "output": text, "latency_ms": round(ms), "error": error} | score(item, text)
        rows.append(row)
        if on_row:
            on_row(index, len(items), row)
    kind = items[0].kind if items else "full"
    summary = {"run": name, "model": model, "data": kind, "folder": str(folder)} | extra | summarize(rows, kind)
    folder.mkdir(parents=True)
    with open(folder / "results.csv", "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["id"])
        writer.writeheader()
        writer.writerows(rows)
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
