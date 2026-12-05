import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .intent_rows import SentenceRow

Predictor = Callable[[str], tuple[str, float | None]]
ModelFactory = Callable[[list[SentenceRow]], Predictor]
MAX_FOLDS = 5
MIN_GROUPS = 2
FOLD_SEED = 42


@dataclass(frozen=True)
class Pooled:
    true: list[str]
    pred: list[str]
    conf: list[float | None]
    groups: list[str]


def group_folds(groups: Sequence[str], k: int = MAX_FOLDS, seed: int = FOLD_SEED) -> list[set[str]]:
    """each group lands in exactly one fold"""
    names = sorted(set(groups))
    if len(names) < MIN_GROUPS:
        raise ValueError("need at least 2 writers for cross validation")
    random.Random(seed).shuffle(names)
    count = min(k, len(names))
    return [set(names[index::count]) for index in range(count)]


def cross_validate(rows: Sequence[SentenceRow], factory: ModelFactory, k: int = MAX_FOLDS) -> Pooled:
    """train on the other folds and keep only out of fold predictions"""
    pooled = Pooled([], [], [], [])
    for held_out in group_folds([row.group for row in rows], k):
        train = [row for row in rows if row.group not in held_out]
        predict = factory(train)
        for row in (r for r in rows if r.group in held_out):
            intent, confidence = predict(row.text)
            pooled.true.append(row.intent)
            pooled.pred.append(intent)
            pooled.conf.append(confidence)
            pooled.groups.append(row.group)
    return pooled
