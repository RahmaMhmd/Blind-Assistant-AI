import json
from dataclasses import dataclass
from pathlib import Path

from src.contracts.patterns import MODEL_NAME_PATTERN

CARD_FILE = "serving_card.json"
MAX_VERSION_CHARS = 32


@dataclass(frozen=True)
class ServingCard:
    name: str
    version: str
    calibrated: bool = False
    temperature: float = 1.0
    abstain_threshold: float = 0.0


def load_card(directory: str | Path) -> ServingCard:
    data = json.loads((Path(directory) / CARD_FILE).read_text(encoding="utf-8"))
    card = ServingCard(**data)

    if not MODEL_NAME_PATTERN.match(card.name):
        raise ValueError(f"invalid model name {card.name}")
    if not card.version or len(card.version) > MAX_VERSION_CHARS:
        raise ValueError("version must be 1 to 32 characters")
    return card
