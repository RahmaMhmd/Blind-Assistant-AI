import argparse
import json
from pathlib import Path

from tools.phase3_common import load_audio_config
from tools.phase3_metrics import SECONDS_PER_HOUR, macro_f1, score
from tools.phase3_report import write_run
from datetime import date


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def join(references, predictions, cfg):
    by_id = {p["id"]: p for p in predictions}
    rows = []
    for ref in references:
        pred = by_id.get(ref["id"])
        if pred is None:
            continue
        record = {**ref, "ref": ref["ref"], "pred": pred["pred"], "latency_ms": pred.get("latency_ms")}
        record["scores"], record["error"] = score(ref["task"], record, cfg)
        rows.append(record)
    return rows


def metric_names(rows):
    return sorted({name for row in rows for name in row["scores"]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="predictions")
    parser.add_argument("--references", default="references")
    args = parser.parse_args()
    cfg = load_audio_config()["report"]
    claimed_path = Path(cfg["claimed_file"])
    claimed = json.loads(claimed_path.read_text()) if claimed_path.exists() else {}
    sections = []
    for ref_file in sorted(Path(args.references).glob("*.jsonl")):
        testset, references = ref_file.stem, read_jsonl(ref_file)
        for pred_file in sorted(Path(args.predictions).glob(f"*_{testset}.jsonl")):
            model = pred_file.stem[: -len(testset) - 1]
            rows = join(references, read_jsonl(pred_file), cfg)
            folder = Path(cfg["reports_dir"]) / f"{date.today().isoformat()}_{model}_{testset}"
            body, card = write_run(folder, model, testset, rows, metric_names(rows), cfg, claimed.get(model, {}))
            extra = ""
            if references[0]["task"] in ("intent", "e2e"):
                extra = f"\n\nmacro_f1 (point value): {macro_f1(rows):.4f}"
            if references[0]["task"] == "kws":
                hours = sum(r["duration_s"] for r in rows if r["ref"] is None) / SECONDS_PER_HOUR
                extra = f"\n\nnegative audio in this test set: {hours:.4f} hours"
            sections.append(f"## {model} on {testset}\n\nn={card['n']}, lock={card['dataset_lock_sha256']}, run folder {folder}\n\n{body}{extra}")
    combined = Path(cfg["reports_dir"]) / cfg["combined_name"]
    combined.parent.mkdir(parents=True, exist_ok=True)
    combined.write_text("# Phase 3 voice report\n\n" + ("\n\n".join(sections) or "NOT RUN: no prediction files found") + "\n", encoding="utf-8")
    print(f"{len(sections)} runs written to {combined}")


if __name__ == "__main__":
    main()
