import argparse
import json
from pathlib import Path

from .card import build_result_card
from .report import format_summary, row_records, summarize, summarize_slices, write_report_bundle
from .runner import Row, RunResult
from .tracking import log_evaluation


def import_result_file(args: argparse.Namespace) -> int:
    src = Path(args.json_path)
    if not src.is_file():
        raise FileNotFoundError(f"result json not found: {src}")
    payload = json.loads(src.read_text(encoding="utf-8"))
    raw_rows = payload.get("rows") or payload.get("records") or []
    rows = [
        Row(
            id=str(r["id"]),
            output=r["output"],
            reference=r["reference"],
            seconds=float(r.get("seconds", 0.0)),
            group=r.get("group"),
            metadata=dict(r.get("metadata") or {}),
        )
        for r in raw_rows
    ]
    result = RunResult(
        payload["model"],
        payload["testset"],
        payload["task"],
        rows,
        manifest_sha256=payload.get("manifest_sha256", ""),
    )
    summary = summarize(result)
    slices = summarize_slices(result, args.slice_by) if args.slice_by else None
    card = payload.get("result_card") or build_result_card(
        result.model,
        result.testset,
        result.task,
        len(rows),
        manifest_sha256=result.manifest_sha256,
        condition=payload.get("condition", "imported external GPU/Colab run"),
        model_version=payload.get("model_version"),
        runtime_version=payload.get("runtime_version"),
    )
    print(format_summary(summary))
    if not args.no_report:
        out_dir = Path(args.output_dir) if args.output_dir else None
        bundle_dir = write_report_bundle(result, summary, slices=slices, out_dir=out_dir, result_card=card)
        print(f"\nsaved report bundle: {bundle_dir}")
    if args.track:
        run_id = log_evaluation(summary, row_records(result))
        print(f"saved in MLflow, run id: {run_id}")
    return 0
