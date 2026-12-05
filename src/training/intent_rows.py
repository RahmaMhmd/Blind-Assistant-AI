import csv
from dataclasses import dataclass
from pathlib import Path

from src.service.speech.constants import MISSING_KEY

TEXT_COLUMN = "text"
INTENT_COLUMN = "intent"
GROUP_COLUMN = "written_by"
FALLBACK_GROUP_COLUMN = "speaker_id"
DESTINATION_COLUMN = "destination"


@dataclass(frozen=True)
class SentenceRow:
    text: str
    intent: str
    group: str
    entities: dict


def _entities(row: dict, required_slot: str | None) -> dict:
    value = (row.get(DESTINATION_COLUMN) or "").strip()
    if value:
        return {DESTINATION_COLUMN: value}
    return {MISSING_KEY: [required_slot]} if required_slot else {}


def load_rows(path: str | Path, labels: list[str], required_slots: dict[str, str]) -> list[SentenceRow]:
    """group is the writer so no writer appears on both sides of a split"""
    with Path(path).open(encoding="utf-8", newline="") as handle:
        raw = list(csv.DictReader(handle))

    rows = []
    for number, row in enumerate(raw, start=2):
        group = (row.get(GROUP_COLUMN) or row.get(FALLBACK_GROUP_COLUMN) or "").strip()
        text = (row.get(TEXT_COLUMN) or "").strip()
        intent = (row.get(INTENT_COLUMN) or "").strip()
        if not text or not group or intent not in labels:
            raise ValueError(f"{Path(path).name} row {number}: bad text, group or intent")
        rows.append(SentenceRow(text, intent, group, _entities(row, required_slots.get(intent))))
    return rows
