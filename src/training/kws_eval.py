"""Scores the keyword spotter and writes predictions/<model>_<testset>.jsonl in the shared contract.
Smoke data: predictions are written but no metric is reported."""
import argparse
import csv
import hashlib
import json
import platform
import time
from datetime import date
from pathlib import Path

import numpy as np

from src.training import kws_data as kd
from src.training import kws_metrics as km
from src.training.kws_features import HOP, SR, WINDOW_SAMPLES, fit_window, log_mel


class OnnxPredictor:
    def __init__(self, model_path, labels, threshold=0.5):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.labels, self.threshold = labels, threshold

    def probs(self, window: np.ndarray):
        """Latency starts when the window is available and ends when probabilities are returned.
        It includes log-mel extraction. Host CPU only, not a phone number."""
        t0 = time.perf_counter()
        x = log_mel(window)[None, None].astype(np.float32)
        logits = self.session.run(None, {self.input_name: x})[0][0].astype(np.float64)
        p = np.exp(logits - logits.max())
        return p / p.sum(), (time.perf_counter() - t0) * 1000.0

    def decide(self, p):
        """(keyword or None, score). Background argmax or a score below the threshold is no detection."""
        i = int(np.argmax(p))
        score = float(p[i]) if i != 0 else 0.0
        return (self.labels[i] if i != 0 and score >= self.threshold else None), score


def score_clips(rows, root, predictor):
    out = []
    for r in rows:
        p, ms = predictor.probs(fit_window(kd.read_wav(Path(root) / r.file)))
        kw, score = predictor.decide(p)
        out.append({"id": r.file, "pred": kw, "confidence": score, "latency_ms": ms,
                    "condition": r.condition})
    return out


def score_stream(paths, predictor, hop_s=0.25):
    times, scores, keywords, total_s, offset = [], [], [], 0.0, 0.0
    for path in paths:
        x = kd.read_wav(path)
        hop = int(hop_s * SR)
        for start in range(0, max(1, x.size - WINDOW_SAMPLES + 1), hop):
            p, _ = predictor.probs(fit_window(x[start:start + WINDOW_SAMPLES]))
            top_i = int(np.argmax(p))
            kw = predictor.labels[top_i] if top_i != 0 else None
            sc = float(p[top_i]) if top_i != 0 else 0.0
            times.append(offset + (start + WINDOW_SAMPLES) / SR)
            scores.append(sc)
            keywords.append(kw)
        offset += x.size / SR
        total_s += x.size / SR
    return np.array(times), np.array(scores), keywords, total_s / 3600.0


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_result(rows, preds, labels, args, smoke, sheet_hash):
    card = {"machine": platform.platform(), "python": platform.python_version(),
            "dataset_sheet_sha256": sheet_hash, "split": args.split, "n": len(rows),
            "base_commit": args.base_commit, "date": date.today().isoformat(),
            "conditions": sorted({r.condition for r in rows}),
            "metric": "FRR = (missed + wrong keyword) / n per command and condition",
            "latency_definition": "window available to probabilities returned, includes log-mel, host CPU",
            "threshold": args.threshold, "threshold_status": "placeholder, choose on dev negatives only"}
    if smoke:
        return {"card": card, "smoke": True, "metrics": "WITHHELD, synthetic smoke data"}
    recs = [{"speaker": r.speaker, "intent": kd.label_of(r, labels), "condition": r.condition,
             "pred": p["pred"]} for r, p in zip(rows, preds) if kd.label_of(r, labels) != kd.BACKGROUND]
    speakers = sorted({x["speaker"] for x in recs})
    interval = km.bootstrap_frr_by_speaker(recs)
    res = {"card": card, "smoke": False, "frr": km.frr_table(recs),
           "per_speaker": km.per_speaker_frr(recs), "n_speakers": len(speakers),
           "frr_interval_95_by_speaker": interval}
    if interval is None:
        res["note"] = f"descriptive only, n={len(speakers)} speakers, no interval"
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", required=True)
    ap.add_argument("--audio-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--labels", required=True, help="labels.json written by kws_train")
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--final", action="store_true", help="required to touch the locked test split")
    ap.add_argument("--negatives", nargs="*", default=[])
    ap.add_argument("--neg-sheet", help="seed_negatives_splits.csv (dev for threshold, test for FA/hr)")
    ap.add_argument("--neg-root", help="root folder for --neg-sheet audio files")
    ap.add_argument("--max-fa-per-hour", type=float, help="choose threshold on dev negatives <= this FA/hr")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--base-commit", default="e83a2f9")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=".")
    a = ap.parse_args(argv)

    smoke = a.smoke or "dev_smoke" in str(Path(a.sheet).resolve())
    if a.split in kd.TEST_SPLITS and not a.final:
        raise kd.LockedTestError("pass --final to evaluate the locked test split")
    rows = kd.select(kd.read_sheet(a.sheet), a.split, allow_test=a.final)
    labels = json.loads(Path(a.labels).read_text(encoding="utf-8"))
    threshold = a.threshold
    pred = OnnxPredictor(a.model, labels, threshold)

    neg_paths = [Path(p) for p in a.negatives]
    threshold_status = "placeholder, choose on dev negatives only"
    if a.neg_sheet:
        neg_rows_all = kd.read_negative_splits(a.neg_sheet)
        neg_root = Path(a.neg_root or a.audio_root)
        if a.max_fa_per_hour is not None:
            dev_paths = [neg_root / r["file"] for r in kd.select_negatives(neg_rows_all, "dev")]
            dt, ds, _, dhours = score_stream(dev_paths, pred)
            threshold = km.threshold_for_max_fa(dt, ds, dhours, a.max_fa_per_hour)
            pred.threshold = threshold
            a.threshold = threshold
            threshold_status = f"chosen on dev negatives ({dhours:.4f}h) <= {a.max_fa_per_hour}/h"
        neg_split = "test" if a.split in kd.TEST_SPLITS else "dev"
        neg_paths = [neg_root / r["file"] for r in kd.select_negatives(neg_rows_all, neg_split, allow_test=a.final)]

    preds = score_clips(rows, a.audio_root, pred)
    out = Path(a.out)
    testset = f"{a.split}"
    write_jsonl(out / "predictions" / f"{a.name}_{testset}.jsonl", preds)
    sheet_hash = hashlib.sha256(Path(a.sheet).read_bytes()).hexdigest()
    result = build_result(rows, preds, labels, a, smoke, sheet_hash)
    result["card"]["threshold_status"] = threshold_status
    if neg_paths:
        t, s, kws, hours = score_stream(neg_paths, pred)
        neg_rows = [{"id": f"stream@{x:.2f}", "pred": kw if sc >= threshold else None,
                     "confidence": float(sc), "latency_ms": None, "condition": "negative"}
                    for x, sc, kw in zip(t, s, kws)]
        write_jsonl(out / "predictions" / f"{a.name}_{testset}_negatives.jsonl", neg_rows)
        if not smoke:
            result["false_accepts_per_hour"] = km.false_accepts_per_hour(t, s, threshold, hours)
            result["negative_hours"] = hours
            if hours < 1.0:
                result["negative_note"] = "under 1 hour of negatives, the estimate is very wide"
    folder = out / "reports" / f"{date.today().isoformat()}_{a.name}_{testset}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    (folder / "report.md").write_text(
        "# Keyword spotter report\n\n" + ("SMOKE RUN: pipeline check only, no metrics reported.\n"
        if smoke else "See result.json. Values are descriptive unless an interval is shown.\n"))
    if not smoke:
        bad = sorted((p for p, r in zip(preds, rows) if p["pred"] != kd.label_of(r, labels)
                      and kd.label_of(r, labels) != kd.BACKGROUND),
                     key=lambda p: -(p["confidence"] or 0))[:20]
        with open(folder / "errors.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "pred", "confidence", "condition"])
            w.writerows([[b["id"], b["pred"], b["confidence"], b["condition"]] for b in bad])
    print("wrote", folder, "smoke" if smoke else "")


if __name__ == "__main__":
    main()
