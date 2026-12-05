from collections import Counter

import pytest

from src.training.intent_bootstrap import bootstrap_ci, intervals_overlap

GROUPS = [g for g in "abcdefghij" for _ in range(3)]
VALUES = [index % 5 for index in range(len(GROUPS))]
DRAWS = 500


def mean_of(indices):
    return sum(VALUES[i] for i in indices) / len(indices)


def test_interval_contains_the_point_estimate():
    low, high = bootstrap_ci(mean_of, GROUPS, n_boot=DRAWS)

    assert low <= mean_of(range(len(VALUES))) <= high


def test_same_seed_gives_the_same_interval():
    assert bootstrap_ci(mean_of, GROUPS, n_boot=DRAWS) == bootstrap_ci(mean_of, GROUPS, n_boot=DRAWS)


def test_whole_groups_are_resampled_together():
    seen = []

    def spy(indices):
        seen.append(Counter(GROUPS[i] for i in indices))
        return 0.0

    bootstrap_ci(spy, GROUPS, n_boot=DRAWS)
    group_size = Counter(GROUPS)

    assert all(count % group_size[name] == 0 for draw in seen for name, count in draw.items())


def test_few_valid_draws_gives_no_interval():
    assert bootstrap_ci(lambda indices: None, GROUPS, n_boot=DRAWS) is None


def test_a_single_group_still_returns_an_interval():
    low, high = bootstrap_ci(mean_of, ["only"] * len(VALUES), n_boot=DRAWS)

    assert low == high


@pytest.mark.parametrize("first,second,expected", [((0, 1), (1, 2), True), ((0, 1), (1.1, 2), False)])
def test_overlap(first, second, expected):
    assert intervals_overlap(first, second) is expected
