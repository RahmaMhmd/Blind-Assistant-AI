"""Writes a synthetic dev_smoke dataset (tones and noise, not speech) to test the pipeline.
Never use its output as an accuracy number."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from src.training.kws_data import COLUMNS
from src.training.kws_features import SR

LABELS = {"WAKE_WORD": (400, 900), "READ_DOCUMENT": (600, 1300), "STOP_CANCEL": (800, 1700)}
CONDITIONS = ("quiet_room", "street_traffic", "tv_kitchen", "phone_in_pocket")
SPEAKERS = ("s1", "s2", "s3", "s4", "s5")
TEST_SPEAKERS = ("s4", "s5")


def _tone(f1, f2, rng, n=SR):
    t = np.arange(n) / SR
    env = np.hanning(n)
    return 0.4 * env * (np.sin(2 * np.pi * f1 * t) + np.sin(2 * np.pi * f2 * t)) / 2


def _write(path, x):
    wavfile.write(path, SR, (np.clip(x, -1, 1) * 32767).astype(np.int16))


def build(out: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    (out / "noise").mkdir(exist_ok=True)
    (out / "negatives").mkdir(exist_ok=True)
    rows = []
    for si, spk in enumerate(SPEAKERS):
        for intent, (f1, f2) in list(LABELS.items()) + [("UNKNOWN", (1100, 2300))]:
            for cond in CONDITIONS:
                x = _tone(f1 * (1 + 0.03 * si), f2, rng, int(SR * rng.uniform(0.8, 1.4)))
                x = x + 0.05 * rng.standard_normal(x.size)
                name = f"audio/{spk}_{intent}_{cond}_1.wav"
                _write(out / name, x)
                rows.append({"file": name, "speaker": spk,
                             "split": "test" if spk in TEST_SPEAKERS else "train", "intent": intent,
                             "phrase_id": f"{intent}_p1", "text": "SMOKE",
                             "kws_core": int(intent in LABELS), "condition": cond, "take": 1})
    for i in range(3):
        _write(out / f"noise/n{i}.wav", 0.1 * rng.standard_normal(SR * 5))
    _write(out / "negatives/neg_dev.wav", 0.05 * rng.standard_normal(SR * 60))
    with open(out / "sheet.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    (out / "README.md").write_text("SYNTHETIC SMOKE DATA. Tones and noise. Pipeline tests only. "
                                   "No accuracy from this folder may go in any report.\n")
    return out / "sheet.csv"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    p = build(Path(ap.parse_args().out))
    print(p, hashlib.sha256(p.read_bytes()).hexdigest())
