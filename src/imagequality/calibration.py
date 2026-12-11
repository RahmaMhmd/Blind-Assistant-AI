import csv
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

from .assess import Reading, classify, measure
from .thresholds import Thresholds, save_thresholds


def collect(rows, image_dir, long_side):
    feats, labels = [], []
    for r in rows:
        reading = measure((Path(image_dir) / r["file"]).read_bytes(), long_side)
        feats.append((reading.sharpness, reading.brightness))
        labels.append(r["quality"])
    return np.array(feats), np.array(labels)


def predict(X, min_brightness, min_sharpness):
    return np.where(X[:, 1] < min_brightness, "dark",
                    np.where(X[:, 0] < min_sharpness, "blur", "sharp"))


def search(X, y, idx):
    best = (-1.0, 0.0, 0.0)
    for b in np.percentile(X[idx, 1], range(1, 100, 2)):
        for s in np.percentile(X[idx, 0], range(1, 100, 2)):
            acc = np.mean(predict(X[idx], b, s) == y[idx])
            if acc > best[0]:
                best = (float(acc), float(b), float(s))
    return best


def calibrate(manifest, image_dir, long_side, labels, test_size, seed,
              thresholds_path, report_dir):
    with open(manifest, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    X, y = collect(rows, image_dir, long_side)
    tr, te = train_test_split(np.arange(len(y)), test_size=test_size,
                              stratify=y, random_state=seed)

    acc_tr, b, s = search(X, y, tr)
    thr = Thresholds(long_side=long_side, min_brightness=b, min_sharpness=s,
                     calibrated_on=date.today().isoformat())
    save_thresholds(Path(thresholds_path), thr)

    # verify with the same classify() the app will use
    pred = [classify(Reading(X[i, 0], X[i, 1]), thr).value for i in te]
    cm = confusion_matrix(y[te], pred, labels=labels)

    lines = [
        f"train accuracy: {acc_tr:.3f}",
        f"test accuracy: {accuracy_score(y[te], pred):.3f}",
        f"labels: {labels}",
        "confusion matrix (rows=true, cols=pred):",
        str(cm),
    ]
    lines += [f"recall {l}: {cm[i, i] / cm[i].sum():.3f}" for i, l in enumerate(labels)]
    lines += [f"min_brightness: {b:.2f}", f"min_sharpness: {s:.2f}"]

    out = Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))