import pytest

from src.evaluation.normalization import get_normalizer
from src.service.speech.constants import MISSING_KEY, UNKNOWN_INTENT
from src.service.speech.intent_rules import RuleIntentEngine
from tests.speech.support import smoke_cases


@pytest.mark.parametrize("case", smoke_cases(), ids=lambda case: case["intent"])
def test_smoke_sentences_map_to_their_intent(intent_service, case):
    result = intent_service.classify(case["text"], "ar-EG")

    assert result.intent == case["intent"]
    assert result.isSupported == (case["intent"] != UNKNOWN_INTENT)


def test_destination_slot_is_extracted(intent_service):
    case = next(c for c in smoke_cases() if c["destination"])
    result = intent_service.classify(case["text"], "ar-EG")

    assert result.entities == {"destination": case["destination"]}
    assert result.requiresClarification is False


def test_missing_destination_asks_for_clarification(intent_service):
    case = next(c for c in smoke_cases() if c["missing"])
    result = intent_service.classify(case["text"], "ar-EG")

    assert result.entities == {MISSING_KEY: [case["missing"]]}
    assert result.requiresClarification is True


def test_unknown_has_no_entities_and_no_clarification(intent_service):
    result = intent_service.classify("nothing matches here", "en-US")

    assert result.entities == {}
    assert result.requiresClarification is False
    assert result.confidence is None


def test_rule_engine_never_reports_confidence(intent_service):
    for case in smoke_cases():
        assert intent_service.classify(case["text"], "ar-EG").confidence is None


def test_equal_length_tie_between_intents_abstains():
    engine = RuleIntentEngine([("A", "alpha beta"), ("B", "alpha beta")], get_normalizer())

    assert engine.classify("alpha beta", "en").intent == UNKNOWN_INTENT


def test_longer_phrase_beats_shorter_phrase():
    patterns = [("A", "alpha"), ("B", "alpha beta")]
    engine = RuleIntentEngine(patterns, get_normalizer())

    assert engine.classify("please alpha beta now", "en").intent == "B"


def test_partial_word_does_not_match():
    engine = RuleIntentEngine([("A", "alpha")], get_normalizer())

    assert engine.classify("alphabet", "en").intent == UNKNOWN_INTENT
