from collections.abc import Sequence

from src.service.speech.constants import UNKNOWN_INTENT


def accuracy(true: Sequence[str], pred: Sequence[str]) -> float | None:
    if not true:
        return None
    return sum(t == p for t, p in zip(true, pred)) / len(true)


def per_class_recall(true: Sequence[str], pred: Sequence[str], labels: Sequence[str]) -> dict:
    """None marks a class with no test items"""
    out = {}
    for label in labels:
        pairs = [p for t, p in zip(true, pred) if t == label]
        out[label] = sum(p == label for p in pairs) / len(pairs) if pairs else None
    return out


def macro_f1(true: Sequence[str], pred: Sequence[str], labels: Sequence[str]) -> float | None:
    scores = []
    for label in labels:
        support = sum(t == label for t in true)
        if not support:
            continue
        tp = sum(t == label and p == label for t, p in zip(true, pred))
        predicted = sum(p == label for p in pred)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support
        total = precision + recall
        scores.append(2 * precision * recall / total if total else 0.0)
    return sum(scores) / len(scores) if scores else None


def false_accept_rate(true: Sequence[str], pred: Sequence[str]) -> float | None:
    """share of out of scope items that ended as a supported intent"""
    wrong = [p for t, p in zip(true, pred) if t == UNKNOWN_INTENT]
    if not wrong:
        return None
    return sum(p != UNKNOWN_INTENT for p in wrong) / len(wrong)


def slot_exact_match(refs: Sequence[dict], preds: Sequence[dict], normalize) -> float | None:
    """only items whose reference has entities are scored"""
    def clean(entities: dict) -> dict:
        return {k: v if isinstance(v, list) else normalize(str(v)) for k, v in entities.items()}

    scored = [(clean(r), clean(p)) for r, p in zip(refs, preds) if r]
    if not scored:
        return None
    return sum(r == p for r, p in scored) / len(scored)
