import csv
from dataclasses import dataclass
from pathlib import Path

from .constants import UNKNOWN_INTENT

INTENT_COLUMN = "intent"
SUPPORTED_COLUMN = "supported"
KIND_COLUMN = "kind"
SLOT_COLUMN = "required_slot"
ALT_SLOT_COLUMN = "slot_names"
NEEDS_SLOT_COLUMN = "needs_slot"
OUT_OF_SCOPE_KIND = "out_of_scope"
FALSE_VALUES = frozenset({"0", "false", "no"})


@dataclass(frozen=True)
class CommandSpec:
    intent: str
    required_slot: str | None


class CommandList:
    """supported intents and the slot each one must have"""

    def __init__(self, specs: list[CommandSpec]):
        self._specs = {spec.intent: spec for spec in specs}

    @property
    def labels(self) -> list[str]:
        return [*sorted(self._specs), UNKNOWN_INTENT]

    def is_supported(self, intent: str) -> bool:
        return intent in self._specs

    def required_slot(self, intent: str) -> str | None:
        spec = self._specs.get(intent)
        return spec.required_slot if spec else None


def load_command_list(path: str | Path) -> CommandList:
    lines = [
        line
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    reader = csv.DictReader(lines)
    if INTENT_COLUMN not in (reader.fieldnames or []):
        raise ValueError(f"command list needs column {INTENT_COLUMN}")
    rows = list(reader)

    specs = []
    for row in rows:
        intent = (row[INTENT_COLUMN] or "").strip()
        flag = (row.get(SUPPORTED_COLUMN) or "true").strip().lower()
        kind = (row.get(KIND_COLUMN) or "").strip().lower()
        if not intent or intent == UNKNOWN_INTENT or flag in FALSE_VALUES or kind == OUT_OF_SCOPE_KIND:
            continue
        slot = (row.get(SLOT_COLUMN) or "").strip() or None
        if slot is None and (row.get(NEEDS_SLOT_COLUMN) or "").strip().lower() == "yes":
            slot = (row.get(ALT_SLOT_COLUMN) or "").strip() or None
        specs.append(CommandSpec(intent, slot))

    if not specs:
        raise ValueError("command list has no supported intent")
    return CommandList(specs)
