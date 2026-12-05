import numpy as np
import pytest

from src.service.speech.constants import UNKNOWN_INTENT as U
from src.training.intent_abstain import abstain_curve, choose_threshold
from src.training.intent_calibrate import expected_calibration_error, fit_temperature, softmax

SEED = 7
CLASSES = 4
ITEMS = 4000
TRUE_TEMPERATURE = 2.5
TOLERANCE = 0.2


def sample_targets(logits, temperature, rng):
    probs = softmax(logits, temperature)
    return np.array([rng.choice(CLASSES, p=row) for row in probs])


def test_fit_recovers_the_temperature_used_to_make_the_labels():
    rng = np.random.default_rng(SEED)
    logits = rng.normal(0, 3, size=(ITEMS, CLASSES))
    targets = sample_targets(logits, TRUE_TEMPERATURE, rng)

    assert fit_temperature(logits, targets) == pytest.approx(TRUE_TEMPERATURE, rel=TOLERANCE)


def test_overconfident_model_gets_a_temperature_above_one():
    rng = np.random.default_rng(SEED)
    logits = rng.normal(0, 3, size=(ITEMS, CLASSES))

    assert fit_temperature(logits, sample_targets(logits, TRUE_TEMPERATURE, rng)) > 1.0


def test_ece_of_a_wrong_confident_model():
    assert expected_calibration_error([1.0] * 10, [True] * 5 + [False] * 5) == pytest.approx(0.5)


def test_ece_of_a_calibrated_model_is_zero():
    assert expected_calibration_error([0.8] * 10, [True] * 8 + [False] * 2) == pytest.approx(0.0)


TRUE = ["A", "A", "A", U, U, U]
PRED = ["A", "A", "A", "A", "A", U]
CONF = [0.9, 0.8, 0.6, 0.7, 0.4, 0.95]


def test_curve_is_monotone_and_ends_at_zero_coverage():
    curve = abstain_curve(TRUE, PRED, CONF)

    assert all(a.coverage >= b.coverage for a, b in zip(curve, curve[1:]))
    assert curve[-1].coverage == 0.0 and curve[-1].false_accept == 0.0


def test_threshold_is_the_lowest_one_under_the_cap():
    point = choose_threshold(abstain_curve(TRUE, PRED, CONF), far_cap=0.5)

    assert point.threshold == pytest.approx(0.6)
    assert point.false_accept == pytest.approx(1 / 3)
    assert point.coverage == pytest.approx(1.0)


def test_zero_cap_forces_a_higher_threshold():
    point = choose_threshold(abstain_curve(TRUE, PRED, CONF), far_cap=0.0)

    assert point.threshold > 0.7 and point.false_accept == 0.0


def test_no_negatives_means_no_threshold():
    curve = abstain_curve(["A", "A"], ["A", "A"], [0.9, 0.8])

    assert choose_threshold(curve, far_cap=0.02) is None
