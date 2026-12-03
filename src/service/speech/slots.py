from collections.abc import Callable
from pathlib import Path

from .command_list import CommandList
from .constants import MISSING_KEY
from .rule_tables import padded, read_rows

INTENT_COLUMN = "intent"
SLOT_COLUMN = "slot"
MARKER_COLUMN = "marker"
COLUMNS = (INTENT_COLUMN, SLOT_COLUMN, MARKER_COLUMN)


class SlotExtractor:
    """slot value is the text after a marker phrase"""

    def __init__(self, rules: list[dict], commands: CommandList, normalize: Callable[[str], str]):
        self._commands = commands
        self._normalize = normalize
        self._rules = [
            (r[INTENT_COLUMN], r[SLOT_COLUMN], padded(normalize(r[MARKER_COLUMN])))
            for r in rules
            if normalize(r[MARKER_COLUMN])
        ]

    def extract(self, text: str, intent: str) -> dict:
        haystack = padded(self._normalize(text))
        entities: dict = {}

        for rule_intent, slot, marker in self._rules:
            if rule_intent != intent or slot in entities or marker not in haystack:
                continue
            value = haystack.split(marker, 1)[1].strip()
            if value:
                entities[slot] = value

        required = self._commands.required_slot(intent)
        if required and required not in entities:
            entities[MISSING_KEY] = [required]
        return entities


def load_slot_extractor(path, commands: CommandList, normalize) -> SlotExtractor:
    return SlotExtractor(read_rows(Path(path), COLUMNS), commands, normalize)
