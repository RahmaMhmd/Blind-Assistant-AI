from collections.abc import Callable
from pathlib import Path

from .constants import UNKNOWN_INTENT
from .intent_types import IntentPrediction
from .rule_tables import padded, read_rows

INTENT_COLUMN = "intent"
PATTERN_COLUMN = "pattern"
RULE_VERSION = "rules-1"


class RuleIntentEngine:
    """longest normalized phrase wins and a tie between intents abstains"""

    name = "rule-intent"
    version = RULE_VERSION

    def __init__(self, patterns: list[tuple[str, str]], normalize: Callable[[str], str]):
        self._normalize = normalize
        self._patterns = [
            (padded(normalize(pattern)), intent, len(normalize(pattern)))
            for intent, pattern in patterns
            if normalize(pattern)
        ]

    def classify(self, text: str, language: str) -> IntentPrediction:
        haystack = padded(self._normalize(text))
        hits = [(size, intent) for needle, intent, size in self._patterns if needle in haystack]

        if not hits:
            return IntentPrediction(UNKNOWN_INTENT, None)

        best = max(size for size, _ in hits)
        winners = {intent for size, intent in hits if size == best}

        if len(winners) != 1:
            return IntentPrediction(UNKNOWN_INTENT, None)

        return IntentPrediction(winners.pop(), None)


def load_rule_engine(path: str | Path, normalize: Callable[[str], str]) -> RuleIntentEngine:
    rows = read_rows(path, (INTENT_COLUMN, PATTERN_COLUMN))
    return RuleIntentEngine([(r[INTENT_COLUMN], r[PATTERN_COLUMN]) for r in rows], normalize)
