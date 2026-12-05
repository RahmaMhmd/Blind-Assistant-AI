"""Metrics for the keyword spotter. Pure numpy."""
from collections import defaultdict

import numpy as np

MIN_SPEAKERS_FOR_INTERVAL = 5


def frr_table(records: list[dict]) -> dict:
    """records: {speaker, intent, condition, pred}. A reject is pred != intent (missing or wrong keyword)."""
    cells = defaultdict(lambda: [0, 0, 0])
    for r in records:
        for key in ((r["intent"], r["condition"]), (r["intent"], "ALL")):
            c = cells[key]
            c[0] += 1
            c[1] += r["pred"] is None
            c[2] += (r["pred"] is not None and r["pred"] != r["intent"])
    return {f"{k[0]}|{k[1]}": {"n": v[0], "missed": v[1], "wrong_keyword": v[2],
                               "frr": (v[1] + v[2]) / v[0]} for k, v in sorted(cells.items())}


def per_speaker_frr(records: list[dict]) -> dict:
    by = defaultdict(lambda: [0, 0])
    for r in records:
        by[r["speaker"]][0] += 1
        by[r["speaker"]][1] += r["pred"] != r["intent"]
    return {s: {"n": n, "frr": bad / n} for s, (n, bad) in sorted(by.items())}


def bootstrap_frr_by_speaker(records: list[dict], n_boot: int = 1000, seed: int = 0):
    """95% interval resampled by speaker. Returns None below MIN_SPEAKERS_FOR_INTERVAL speakers."""
    speakers = sorted({r["speaker"] for r in records})
    if len(speakers) < MIN_SPEAKERS_FOR_INTERVAL:
        return None
    groups = {s: [r["pred"] != r["intent"] for r in records if r["speaker"] == s] for s in speakers}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(speakers), size=len(speakers), replace=True)
        flat = [x for i in pick for x in groups[speakers[i]]]
        vals.append(np.mean(flat))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def count_detections(times_s: np.ndarray, scores: np.ndarray, threshold: float,
                     refractory_s: float = 1.5) -> int:
    """Detections on a stream: window score >= threshold, merged inside the refractory period."""
    count, last = 0, -np.inf
    for t, s in zip(times_s, scores):
        if s >= threshold and t - last >= refractory_s:
            count += 1
            last = t
    return count


def false_accepts_per_hour(times_s, scores, threshold: float, hours: float,
                           refractory_s: float = 1.5) -> float:
    if hours <= 0:
        raise ValueError("hours must be positive")
    return count_detections(np.asarray(times_s), np.asarray(scores), threshold, refractory_s) / hours


def threshold_for_max_fa(times_s, scores, hours: float, max_per_hour: float,
                         refractory_s: float = 1.5) -> float:
    """Lowest threshold whose false accepts per hour on the given negatives is at most max_per_hour.
    Use dev negatives only."""
    cands = np.unique(np.concatenate([np.asarray(scores), [1.0 + 1e-6]]))
    for thr in cands:
        if false_accepts_per_hour(times_s, scores, float(thr), hours, refractory_s) <= max_per_hour:
            return float(thr)
    return float(cands[-1])
