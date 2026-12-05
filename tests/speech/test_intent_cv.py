import pytest

from src.service.speech.constants import UNKNOWN_INTENT as U
from src.training.intent_cv import cross_validate, group_folds
from src.training.intent_rows import SentenceRow
from src.training.intent_select import Candidate, FAR_CAP, score, select

WRITERS = [f"w{n}" for n in range(6)]
LABELS = ["A", "B", U]


def make_rows():
    return [SentenceRow(f"{label} {writer} {n}", label, writer, {}) for writer in WRITERS for label in LABELS for n in range(2)]


def test_every_writer_is_in_exactly_one_fold():
    folds = group_folds(WRITERS * 3, k=3)

    assert sorted(w for fold in folds for w in fold) == sorted(WRITERS)


def test_folds_never_exceed_the_writer_count():
    assert len(group_folds(["x", "y"], k=5)) == 2


def test_one_writer_cannot_be_cross_validated():
    with pytest.raises(ValueError):
        group_folds(["x", "x"])


def test_training_rows_never_share_a_writer_with_the_held_out_rows():
    def factory(train):
        train_writers = {row.group for row in train}

        def predict(text):
            assert text.split()[1] not in train_writers
            return text.split()[0], None

        return predict

    assert len(cross_validate(make_rows(), factory, k=3).true) == len(make_rows())


def test_out_of_fold_predictions_cover_each_row_once():
    pooled = cross_validate(make_rows(), lambda train: (lambda text: (U, None)), k=3)

    assert sorted(pooled.groups) == sorted(row.group for row in make_rows())


def test_perfect_predictor_scores_one():
    pooled = cross_validate(make_rows(), lambda train: (lambda text: (text.split()[0], None)), k=3)

    assert score("perfect", 1, pooled, LABELS).macro_f1 == 1.0


def cand(name, complexity, f1, far, ci):
    return Candidate(name, complexity, f1, ci, far)


def test_selection_ignores_candidates_over_the_false_accept_cap():
    leaky = cand("leaky", 1, 0.99, FAR_CAP + 0.01, (0.98, 1.0))
    safe = cand("safe", 2, 0.80, 0.0, (0.7, 0.9))

    assert select([leaky, safe]).name == "safe"


def test_overlapping_intervals_prefer_the_simpler_model():
    simple = cand("simple", 1, 0.90, 0.0, (0.85, 0.95))
    heavy = cand("heavy", 3, 0.93, 0.0, (0.88, 0.98))

    assert select([simple, heavy]).name == "simple"


def test_separated_intervals_prefer_the_better_model():
    simple = cand("simple", 1, 0.70, 0.0, (0.65, 0.75))
    heavy = cand("heavy", 3, 0.93, 0.0, (0.88, 0.98))

    assert select([simple, heavy]).name == "heavy"


def test_nobody_eligible_means_no_choice():
    assert select([cand("none", 1, 0.9, None, (0.8, 1.0))]) is None
