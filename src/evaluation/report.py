from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean

from .acceptance import evaluate_acceptance
from .bootstrap import DEFAULT_RESAMPLES, DEFAULT_SEED, compute_bootstrap_ci
from .card import build_result_card
from .config import REPO_ROOT
from .metrics.classification import per_class_recall
from .report_errors import PRIMARY_METRIC_BY_TASK, export_errors_csv, metric_for, row_records, worst_failures
from .report_format import DISPLAY_LIMIT, FLOAT_DIGITS, SCORE_DIGITS, format_ci_table as _format_ci_table, format_rows, format_summary
from .runner import Row, RunResult


def summarize(
    result: RunResult,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    feature: str | None = None,
) -> dict:
    refs = [row.reference for row in result.rows]
    hyps = [row.output for row in result.rows]
    groups = [row.group for row in result.rows]
    scores = metric_for(result)(refs, hyps)
    seconds = [row.seconds for row in result.rows] if result.rows else [0.0]
    ci, cls_ci, ci_method = compute_bootstrap_ci(
        result.task, refs, hyps, groups=groups, n_resamples=n_resamples, seed=seed
    )
    out = {
        "model": result.model,
        "testset": result.testset,
        "task": result.task,
        "samples": len(result.rows),
        **scores,
        "mean_seconds": mean(seconds),
        "max_seconds": max(seconds),
        "ci": ci,
        "ci_method": ci_method,
    }
    if result.task in ("image_classification", "intent_classification") and result.rows:
        out["per_class_recall"] = per_class_recall(refs, hyps)
        if cls_ci:
            out["per_class_recall_ci"] = cls_ci
    out["acceptance"] = evaluate_acceptance(out, feature=feature)
    return out


def summarize_slices(
    result: RunResult,
    slice_by: str,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, dict]:
    buckets: dict[str, list[Row]] = defaultdict(list)
    for row in result.rows:
        buckets[str(row.metadata.get(slice_by) or "unknown")].append(row)
    slices: dict[str, dict] = {}
    for key in sorted(buckets):
        sub = RunResult(
            result.model, f"{result.testset}[{slice_by}={key}]", result.task,
            buckets[key], manifest_sha256=result.manifest_sha256,
        )
        slices[key] = summarize(sub, n_resamples=n_resamples, seed=seed)
    return slices


def write_report_bundle(
    result: RunResult,
    summary: dict,
    slices: dict[str, dict] | None = None,
    out_dir: Path | None = None,
    condition: str = "default (local CPU, offline)",
    result_card: dict | None = None,
) -> Path:
    date_str = datetime.now(timezone.utc).date().isoformat()
    target_dir = out_dir or (REPO_ROOT / "reports" / f"{date_str}_{result.model}_{result.testset}")
    target_dir.mkdir(parents=True, exist_ok=True)
    card = result_card or build_result_card(
        result.model, result.testset, result.task, len(result.rows),
        manifest_sha256=result.manifest_sha256, condition=condition,
    )
    payload = {"summary": summary, "slices": slices or {}, "result_card": card}
    (target_dir / "result.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (target_dir / "report.md").write_text(_format_ci_table(summary, slices), encoding="utf-8")
    export_errors_csv(result, target_dir / "errors.csv", limit=20)
    return target_dir
