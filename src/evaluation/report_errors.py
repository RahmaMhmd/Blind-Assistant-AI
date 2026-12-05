import csv
import json
from pathlib import Path

from .metrics import METRICS
from .runner import RunResult

PRIMARY_METRIC_BY_TASK = {
    "speech_recognition": ("wer", True),
    "ocr": ("cer", True),
    "image_classification": ("accuracy", False),
    "intent_classification": ("accuracy", False),
    "object_detection": ("map50", False),
    "keyword_spotting": ("recall", False),
    "scene_description": ("token_f1", False),
}


def metric_for(result: RunResult):
    if result.task not in METRICS:
        raise ValueError(f"no metric for task '{result.task}'")
    return METRICS[result.task]


def row_records(result: RunResult) -> list[dict]:
    metric = metric_for(result)
    return [
        {
            "id": row.id,
            "seconds": row.seconds,
            "reference": row.reference,
            "output": row.output,
            **metric([row.reference], [row.output]),
        }
        for row in result.rows
    ]


def worst_failures(result: RunResult, limit: int = 20) -> list[dict]:
    metric_name, higher_is_worse = PRIMARY_METRIC_BY_TASK.get(result.task, ("accuracy", False))
    records = row_records(result)
    for rec in records:
        val = float(rec.get(metric_name, 0.0))
        rec["primary_metric"] = metric_name
        rec["error_score"] = round(val if higher_is_worse else (1.0 - val), 4)
    records.sort(key=lambda r: (-r["error_score"], -float(r["seconds"]), str(r["id"])))
    return records[:limit]


def export_errors_csv(result: RunResult, out_path: Path, limit: int = 20) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = worst_failures(result, limit=limit)
    fieldnames = ["id", "reference", "prediction", "primary_metric", "metric_value", "error_score", "seconds"]
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            mname = r["primary_metric"]
            ref = r["reference"]
            out = r["output"]
            writer.writerow({
                "id": r["id"],
                "reference": json.dumps(ref, ensure_ascii=False) if isinstance(ref, (dict, list)) else ref,
                "prediction": json.dumps(out, ensure_ascii=False) if isinstance(out, (dict, list)) else out,
                "primary_metric": mname,
                "metric_value": round(float(r.get(mname, 0.0)), 4),
                "error_score": r["error_score"],
                "seconds": round(float(r["seconds"]), 4),
            })
    return out_path
