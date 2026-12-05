import pytest

from src.evaluation.normalization import get_normalizer
from src.service.speech.constants import UNKNOWN_INTENT as U
from src.training.intent_metrics import (
    accuracy,
    false_accept_rate,
    macro_f1,
    per_class_recall,
    slot_exact_match,
)

LABELS = ["A", "B", U]
TRUE = ["A", "A", "B", "B", U, U, U, U]
PRED = ["A", "B", "B", "B", "A", U, U, U]


def test_accuracy_counts_matching_items():
    assert accuracy(TRUE, PRED) == pytest.approx(6 / 8)


def test_accuracy_of_nothing_is_none():
    assert accuracy([], []) is None


def test_per_class_recall():
    recall = per_class_recall(TRUE, PRED, LABELS)

    assert recall == {"A": 0.5, "B": 1.0, U: 0.75}


def test_a_class_without_items_has_no_recall():
    assert per_class_recall(["A"], ["A"], LABELS)["B"] is None


def test_macro_f1_matches_hand_calculation():
    expected = (0.5 + 0.8 + 2 * 0.75 / 1.75) / 3

    assert macro_f1(TRUE, PRED, LABELS) == pytest.approx(expected)


def test_macro_f1_skips_classes_without_items():
    assert macro_f1(["A", "A"], ["A", "A"], LABELS) == 1.0


def test_false_accept_rate_counts_only_out_of_scope_items():
    assert false_accept_rate(TRUE, PRED) == pytest.approx(1 / 4)


def test_false_accept_rate_without_negatives_is_none():
    assert false_accept_rate(["A"], ["A"]) is None


def test_slot_match_ignores_items_without_reference_entities():
    refs = [{"destination": "x y"}, {}, {"missing": ["destination"]}]
    preds = [{"destination": "X  Y"}, {"destination": "z"}, {"missing": ["destination"]}]

    assert slot_exact_match(refs, preds, get_normalizer()) == 1.0


def test_slot_match_is_exact_not_partial():
    refs = [{"destination": "alpha beta"}]
    preds = [{"destination": "alpha"}]

    assert slot_exact_match(refs, preds, get_normalizer()) == 0.0
