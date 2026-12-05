import csv
import hashlib
import json
import platform
import subprocess
from datetime import date
from pathlib import Path

from tools.phase3_metrics import summarize

SLICES = ["condition", "speaker", "noise_source", "snr_db", "input_source"]
NOT_RUN = "NOT RUN"


def run_command(args):
    try:
        return subprocess.run(args, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return NOT_RUN


def lock_hash(testset, cfg):
    path = Path(cfg["locks_dir"]) / f"{testset}.json"
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "NOT FOUND"


def result_card(model, testset, rows, cfg):
    return {
        "machine": platform.platform(),
        "python": platform.python_version(),
        "model": model,
        "model_and_runtime_version": "NOT RECORDED in prediction files",
        "commit": run_command(["git", "rev-parse", "HEAD"]),
        "dataset_lock_sha256": lock_hash(testset, cfg),
        "conditions": sorted({str(r.get("condition")) for r in rows}),
        "n": len(rows),
        "date": date.today().isoformat(),
        "mlflow": NOT_RUN,
    }


def fmt(item):
    if item["value"] is None:
        return "NOT EVALUATED"
    text = f"{item['value']:.4f}"
    if item["low"] is not None:
        return f"{text} [{item['low']:.4f}, {item['high']:.4f}]"
    return f"{text} ({item.get('note', '')})"


def table(rows, names, cfg, claimed):
    lines = ["| slice | metric | measured | n | speakers | claimed |", "|---|---|---|---|---|---|"]
    for key in [None, *SLICES]:
        parts = {"all": rows} if key is None else {}
        if key:
            for row in (r for r in rows if r.get(key) is not None):
                parts.setdefault(f"{key}={row.get(key)}", []).append(row)
        for label, part in sorted(parts.items()):
            for name in names:
                item = summarize(part, name, cfg)
                if item["n"]:
                    lines.append(f"| {label} | {name} | {fmt(item)} | {item['n']} | {item['groups']} | {claimed.get(name, '-')} |")
    return "\n".join(lines)


def write_run(folder, model, testset, rows, names, cfg, claimed):
    folder.mkdir(parents=True, exist_ok=True)
    summary = {name: summarize(rows, name, cfg) for name in names}
    card = result_card(model, testset, rows, cfg)
    (folder / "result.json").write_text(json.dumps({"card": card, "metrics": summary}, indent=2), encoding="utf-8")
    body = table(rows, names, cfg, claimed)
    (folder / "report.md").write_text(f"# {model} on {testset}\n\n{body}\n", encoding="utf-8")
    worst = sorted(rows, key=lambda r: r["error"], reverse=True)[: cfg["worst_cases"]]
    with open(folder / "errors.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "speaker", "condition", "error", "ref", "pred"])
        writer.writerows([r["id"], r["speaker"], r.get("condition"), round(r["error"], 4), json.dumps(r["ref"], ensure_ascii=False), json.dumps(r["pred"], ensure_ascii=False)] for r in worst)
    return body, card
