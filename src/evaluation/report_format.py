import json

from .report_errors import PRIMARY_METRIC_BY_TASK, row_records
from .runner import RunResult

FLOAT_DIGITS = 4
SCORE_DIGITS = 2
DISPLAY_LIMIT = 300


def format_ci_table(summary: dict, slices: dict[str, dict] | None = None) -> str:
    ci = summary.get("ci") or {}
    lines = [
        f"# Evaluation Report: `{summary['model']}` on `{summary['testset']}`",
        "",
        f"- **Acceptance Gate (`configs/acceptance.yaml`):** `{summary.get('acceptance', 'NOT_EVALUATED')}`",
        f"- **Samples:** `{summary['samples']}` | **CI Method:** `{summary.get('ci_method', 'none')}`",
        f"- **Mean Latency:** `{summary['mean_seconds']:.4f}s` | **Max Latency:** `{summary['max_seconds']:.4f}s`",
        "",
        "| Metric | Value | 95% CI |",
        "|---|---|---|",
    ]
    skip = {
        "model", "testset", "task", "samples", "mean_seconds", "max_seconds",
        "ci", "ci_method", "per_class_recall", "per_class_recall_ci", "acceptance",
    }
    for key, val in summary.items():
        if key in skip or isinstance(val, (dict, list)):
            continue
        bounds = ci.get(key)
        ci_str = f"[{bounds[0]:.4f}, {bounds[1]:.4f}]" if bounds else "-"
        val_str = f"{val:.4f}" if isinstance(val, float) else str(val)
        lines.append(f"| {key} | {val_str} | {ci_str} |")

    if summary.get("per_class_recall"):
        lines += ["", "## Per-Class Recall", "", "| Class | Recall | 95% CI |", "|---|---|---|"]
        p_ci = summary.get("per_class_recall_ci") or {}
        for cls, rec in summary["per_class_recall"].items():
            b = p_ci.get(cls)
            b_str = f"[{b[0]:.4f}, {b[1]:.4f}]" if b else "-"
            lines.append(f"| {cls} | {rec:.4f} | {b_str} |")

    if slices:
        metric_name, _ = PRIMARY_METRIC_BY_TASK.get(summary["task"], ("accuracy", False))
        lines += ["", "## Slices", "", f"| Slice | Samples | {metric_name} | 95% CI |", "|---|---|---|---|"]
        for s_key, s_sum in slices.items():
            sb = (s_sum.get("ci") or {}).get(metric_name)
            sb_str = f"[{sb[0]:.4f}, {sb[1]:.4f}]" if sb else "-"
            lines.append(f"| {s_key} | {s_sum['samples']} | {s_sum.get(metric_name, 0.0):.4f} | {sb_str} |")

    return "\n".join(lines) + "\n"


def format_summary(summary: dict) -> str:
    lines = []
    for key, value in summary.items():
        if key == "ci" and isinstance(value, dict):
            ci_str = ", ".join(f"{m}=[{b[0]:.4f}, {b[1]:.4f}]" for m, b in value.items())
            lines.append(f"ci_95: {ci_str}")
        elif isinstance(value, dict):
            lines.append(f"{key}: {json.dumps(value, ensure_ascii=False)}")
        elif isinstance(value, float):
            lines.append(f"{key}: {round(value, FLOAT_DIGITS)}")
        else:
            lines.append(f"{key}: {value}")
    return "\n".join(lines)


def _shorten(value) -> str:
    text = str(value)
    hidden = len(text) - DISPLAY_LIMIT
    return text if hidden <= 0 else f"{text[:DISPLAY_LIMIT]}... (+{hidden} more characters)"


def _scores_text(record: dict, score_names: list[str]) -> str:
    return " ".join(f"{name}={record[name]:.{SCORE_DIGITS}f}" for name in score_names)


def format_rows(result: RunResult) -> str:
    records = row_records(result)
    fixed = {"id", "seconds", "reference", "output"}
    score_names = [name for name in records[0] if name not in fixed] if records else []
    return "\n".join(
        f"[{record['id']}] {record['seconds']:.2f}s {_scores_text(record, score_names)}\n"
        f"  reference: {_shorten(record['reference'])}\n"
        f"  output:    {_shorten(record['output'])}"
        for record in records
    )
