import csv
import json
from pathlib import Path

RESULT_FILE = "result.json"
REPORT_FILE = "report.md"
ERRORS_FILE = "errors.csv"
WORST_COUNT = 20
ERROR_COLUMNS = ["id", "text", "true", "pred", "confidence"]


def write_predictions(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def worst_errors(items: list[dict]) -> list[dict]:
    """wrong answers with the highest confidence come first"""
    wrong = [item for item in items if item["true"] != item["pred"]]
    return sorted(wrong, key=lambda item: -(item["confidence"] or 0.0))[:WORST_COUNT]


def _cell(value) -> str:
    if value is None:
        return "NOT EVALUATED"
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def write_report(folder: Path, result: dict, items: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / RESULT_FILE).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["| metric | value | 95% CI |", "|---|---|---|"]
    for name, entry in result["metrics"].items():
        interval = entry.get("ci")
        text = f"{_cell(interval[0])} to {_cell(interval[1])}" if interval else "NOT EVALUATED"
        lines.append(f"| {name} | {_cell(entry['value'])} | {text} |")
    (folder / REPORT_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (folder / ERRORS_FILE).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ERROR_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(worst_errors(items))
