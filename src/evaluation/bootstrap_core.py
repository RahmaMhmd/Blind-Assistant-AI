from collections import defaultdict
from collections.abc import Sequence
import random

import numpy as np


def resample_indices(
    n: int,
    groups: Sequence[str | None] | None,
    rng: random.Random,
) -> tuple[list[int], bool]:
    if groups and len(groups) == n:
        by_group: dict[str, list[int]] = defaultdict(list)
        for idx, g in enumerate(groups):
            key = g if g else f"__item_{idx}"
            by_group[key].append(idx)
        group_keys = sorted(by_group)
        if len(group_keys) >= 2 and any(g for g in groups):
            chosen = rng.choices(group_keys, k=len(group_keys))
            return [idx for key in chosen for idx in by_group[key]], True
    return rng.choices(range(n), k=n), False


def percentile_ci(values: list[float], alpha: float = 0.95) -> list[float]:
    if not values:
        return [0.0, 0.0]
    lo_q = (1.0 - alpha) / 2.0 * 100.0
    hi_q = (1.0 + alpha) / 2.0 * 100.0
    lo, hi = np.percentile(values, [lo_q, hi_q])
    return [round(float(lo), 4), round(float(hi), 4)]
