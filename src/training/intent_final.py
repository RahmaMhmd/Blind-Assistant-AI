import platform
import time
from datetime import date
from pathlib import Path

from src.evaluation.normalization import get_normalizer

from .intent_bootstrap import bootstrap_ci
from .intent_lock import MARKER_DIR, claim_test_set, lock_hash
from .intent_metrics import accuracy, false_accept_rate, macro_f1, per_class_recall, slot_exact_match
from .intent_outputs import write_predictions, write_report

DEFINITIONS = "macro F1 over classes with items, false accept = out of scope accepted as supported"
MS_PER_SECOND = 1000
MIN_TEST_GROUPS = 3
MIN_CLASS_ITEMS = 10


def _metric(fn, groups, *columns):
    if len(set(groups)) < MIN_TEST_GROUPS:
        return {"value": None, "ci": None}
    pick = lambda idx: fn(*([col[i] for i in idx] for col in columns))
    return {"value": fn(*columns), "ci": bootstrap_ci(pick, groups)}


def _card(rows, model, lock_path, condition):
    return {
        "machine": platform.platform(), "python": platform.python_version(), "model": model,
        "dataset_lock_sha256": lock_hash(lock_path), "condition": condition,
        "n": len(rows), "groups": len({r.group for r in rows}),
        "definitions": DEFINITIONS, "date": date.today().isoformat(),
    }


def run_final(predict, extract_slots, rows, labels, model, testset, lock_path, condition, out_root,
              marker_dir=MARKER_DIR):
    """score a locked test set once and write the standard result files"""
    claim_test_set(model, testset, marker_dir)
    outputs, latencies = [], []
    for row in rows:
        started = time.perf_counter()
        outputs.append(predict(row.text))
        latencies.append((time.perf_counter() - started) * MS_PER_SECOND)

    true, pred = [r.intent for r in rows], [intent for intent, _ in outputs]
    groups = [r.group for r in rows]
    entities = [extract_slots(r.text, p) for r, p in zip(rows, pred)]
    refs = [r.entities for r in rows]
    normalize = get_normalizer()
    slot_fn = lambda a, b: slot_exact_match(a, b, normalize)

    result = {"card": _card(rows, model, lock_path, condition), "metrics": {
        "accuracy": _metric(accuracy, groups, true, pred),
        "macro_f1": _metric(lambda t, p: macro_f1(t, p, labels), groups, true, pred),
        "false_accept_rate": _metric(false_accept_rate, groups, true, pred),
        "slot_exact_match": _metric(slot_fn, groups, refs, entities),
    }}
    support = {name: true.count(name) for name in labels}
    recalls = per_class_recall(true, pred, labels)
    for name in labels:
        enough = support[name] >= MIN_CLASS_ITEMS and len(set(groups)) >= MIN_TEST_GROUPS
        result["metrics"][f"recall_{name}"] = {"value": recalls[name] if enough else None, "ci": None}
    items = [{"id": n, "text": r.text, "true": t, "pred": p, "confidence": c}
             for n, (r, t, (p, c)) in enumerate(zip(rows, true, outputs))]
    write_report(Path(out_root) / f"{date.today().isoformat()}_{model}_{testset}", result, items)
    write_predictions(Path("predictions") / f"{model}_{testset}.jsonl", [
        {"id": i["id"], "pred": {"intent": i["pred"], "entities": e}, "confidence": i["confidence"],
         "latency_ms": ms, "condition": condition} for i, e, ms in zip(items, entities, latencies)])
    return result
