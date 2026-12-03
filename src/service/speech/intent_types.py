from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class IntentPrediction:
    intent: str
    confidence: float | None
    entities: dict[str, Any] = field(default_factory=dict)


class IntentEngine(Protocol):
    name: str
    version: str

    def classify(self, text: str, language: str) -> IntentPrediction: ...
