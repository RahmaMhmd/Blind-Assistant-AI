import math

import pytest

from src.service.speech.calibrated_engine import CalibratedIntentEngine, softmax
from src.service.speech.constants import UNKNOWN_INTENT
from src.service.speech.serving_card import ServingCard

LABELS = ["A", "B", UNKNOWN_INTENT]
SHARP = [4.0, 0.0, 0.0]
FLAT = [0.1, 0.0, 0.0]


def engine(card: ServingCard, logits):
    return CalibratedIntentEngine(lambda text: logits, LABELS, card)


def test_softmax_sums_to_one_and_keeps_order():
    probs = softmax([2.0, 1.0, 0.0], 1.0)

    assert math.isclose(sum(probs), 1.0)
    assert probs[0] > probs[1] > probs[2]


def test_higher_temperature_flattens_probabilities():
    assert max(softmax(SHARP, 3.0)) < max(softmax(SHARP, 1.0))


def test_uncalibrated_model_reports_null_confidence_and_never_abstains():
    result = engine(ServingCard("m", "1"), FLAT).classify("x", "ar")

    assert result.intent == "A"
    assert result.confidence is None


def test_calibrated_model_reports_confidence():
    card = ServingCard("m", "1", calibrated=True, temperature=1.0, abstain_threshold=0.5)
    result = engine(card, SHARP).classify("x", "ar")

    assert result.intent == "A"
    assert result.confidence == pytest.approx(softmax(SHARP, 1.0)[0])


def test_calibrated_model_abstains_under_threshold():
    card = ServingCard("m", "1", calibrated=True, abstain_threshold=0.9)
    result = engine(card, FLAT).classify("x", "ar")

    assert result.intent == UNKNOWN_INTENT
    assert result.confidence is not None


def test_name_and_version_come_from_the_card():
    built = engine(ServingCard("camel-ft", "v3"), SHARP)

    assert (built.name, built.version) == ("camel-ft", "v3")
