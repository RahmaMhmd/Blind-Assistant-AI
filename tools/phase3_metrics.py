from collections import defaultdict

import numpy as np

from src.evaluation.normalization import get_normalizer

SECONDS_PER_HOUR = 3600


def edit_distance(ref, hyp):
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        current = [i]
        for j, h in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r != h)))
        previous = current
    return previous[-1]


def error_pair(ref, hyp):
    if not ref:
        raise ValueError("empty reference after normalization")
    return edit_distance(ref, hyp), len(ref)


def intent_match(ref, pred, with_entities=True):
    if ref["intent"] != pred.get("intent"):
        return False
    entities = pred.get("entities") or {}
    return not with_entities or all(entities.get(k) == v for k, v in ref.get("entities", {}).items())


def asr_scores(record, cfg):
    norm = get_normalizer()
    ref, hyp = norm(record["ref"]), norm(record["pred"] or "")
    words = error_pair(ref.split(), hyp.split())
    return {"wer": words, "cer": error_pair(list(ref), list(hyp))}, words[0] / words[1]


def intent_scores(record, cfg, name="accuracy"):
    ref, pred = record["ref"], record["pred"]
    ok = intent_match(ref, pred)
    scores = {name: (int(ok), 1), f"recall:{ref['intent']}": (int(intent_match(ref, pred, False)), 1)}
    if ref["intent"] == cfg["reject_intent"]:
        scores["oos_false_accept"] = (int(pred.get("intent") != cfg["reject_intent"]), 1)
    return scores, 1.0 - ok


def kws_scores(record, cfg):
    if record["ref"] is None:
        miss = record["pred"] is not None
        return {"false_accepts_per_hour": (int(miss), record["duration_s"] / SECONDS_PER_HOUR)}, float(miss)
    miss = record["pred"] != record["ref"]
    return {"false_reject": (int(miss), 1), f"false_reject:{record['ref']}": (int(miss), 1)}, float(miss)


def score(task, record, cfg):
    if task == "asr":
        return asr_scores(record, cfg)
    if task == "kws":
        return kws_scores(record, cfg)
    return intent_scores(record, cfg, "success" if task == "e2e" else "accuracy")


def ratio(rows, name):
    num = sum(r["scores"][name][0] for r in rows if name in r["scores"])
    den = sum(r["scores"][name][1] for r in rows if name in r["scores"])
    return num / den if den else None


def summarize(rows, name, cfg):
    used = [r for r in rows if name in r["scores"]]
    groups = defaultdict(list)
    for row in used:
        groups[row["speaker"]].append(row)
    out = {"value": ratio(used, name), "n": len(used), "groups": len(groups), "low": None, "high": None}
    if len(groups) < cfg["min_groups"] or len(used) < cfg["min_n"]:
        out["note"] = cfg["insufficient_text"]
        return out
    sums = np.array([[sum(r["scores"][name][i] for r in g) for i in (0, 1)] for g in groups.values()])
    picks = np.random.default_rng(cfg["seed"]).integers(0, len(sums), (cfg["resamples"], len(sums)))
    totals = sums[picks].sum(axis=1)
    values = totals[:, 0] / totals[:, 1]
    out["low"], out["high"] = (float(np.percentile(values, q)) for q in (2.5, 97.5))
    return out


def macro_f1(rows):
    pairs = [(r["ref"]["intent"], r["pred"].get("intent")) for r in rows]
    labels = {a for a, _ in pairs}
    f1s = []
    for label in labels:
        tp = sum(1 for a, b in pairs if a == label and b == label)
        fp = sum(1 for a, b in pairs if a != label and b == label)
        fn = sum(1 for a, b in pairs if a == label and b != label)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f1s) / len(f1s) if f1s else None
