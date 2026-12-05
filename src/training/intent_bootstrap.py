import random
from collections import defaultdict
from collections.abc import Callable, Sequence

N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 20261126
ALPHA = 0.05
MIN_VALID_DRAWS = 100


def bootstrap_ci(
    statistic: Callable[[list[int]], float | None],
    groups: Sequence[str],
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float] | None:
    """resample whole groups so one writer or speaker never splits"""
    members = defaultdict(list)
    for index, group in enumerate(groups):
        members[group].append(index)
    names = sorted(members)
    rng = random.Random(seed)
    draws = []

    for _ in range(n_boot):
        picked = [i for name in (rng.choice(names) for _ in names) for i in members[name]]
        value = statistic(picked)
        if value is not None:
            draws.append(value)

    if len(draws) < MIN_VALID_DRAWS:
        return None
    draws.sort()
    low = draws[int(len(draws) * ALPHA / 2)]
    high = draws[min(len(draws) - 1, int(len(draws) * (1 - ALPHA / 2)))]
    return low, high


def intervals_overlap(first: tuple[float, float], second: tuple[float, float]) -> bool:
    return first[0] <= second[1] and second[0] <= first[1]
