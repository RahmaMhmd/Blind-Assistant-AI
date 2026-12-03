import math
from collections.abc import Callable, Sequence

from .constants import UNKNOWN_INTENT
from .intent_types import IntentPrediction
from .serving_card import ServingCard


def softmax(logits: Sequence[float], temperature: float) -> list[float]:
    scaled = [value / temperature for value in logits]
    top = max(scaled)
    weights = [math.exp(value - top) for value in scaled]
    total = sum(weights)
    return [weight / total for weight in weights]


class CalibratedIntentEngine:
    """confidence is a number only when the card says it was calibrated"""

    def __init__(self, scorer: Callable[[str], Sequence[float]], labels: Sequence[str], card: ServingCard):
        self._scorer = scorer
        self._labels = list(labels)
        self._card = card
        self.name = card.name
        self.version = card.version

    def classify(self, text: str, language: str) -> IntentPrediction:
        probs = softmax(self._scorer(text), self._card.temperature)
        index = max(range(len(probs)), key=probs.__getitem__)
        intent = self._labels[index]

        if not self._card.calibrated:
            return IntentPrediction(intent, None)
        if probs[index] < self._card.abstain_threshold:
            return IntentPrediction(UNKNOWN_INTENT, probs[index])
        return IntentPrediction(intent, probs[index])
