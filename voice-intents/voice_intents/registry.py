from .constants import AVAILABLE, NOT_AVAILABLE, OUT_OF_SCOPE
from .files import read_json, settings

STATUSES = {AVAILABLE, NOT_AVAILABLE, OUT_OF_SCOPE}
REQUIRED = ("id", "status", "requires_confirmation", "min_score", "min_margin", "slots", "synonyms")


def load_intents(slot_names=()):
    spec = read_json(settings()["paths"]["commands"])
    intents = [{**spec["defaults"], **item} for item in spec["intents"]]
    seen = set()
    for item in intents:
        missing = [key for key in REQUIRED if key not in item]
        if missing or item["status"] not in STATUSES or item["id"] in seen:
            raise ValueError(f"bad intent entry: {item.get('id')} {missing}")
        unknown = [name for name in item["slots"] if name not in slot_names]
        if unknown:
            raise ValueError(f"unknown slots in {item['id']}: {unknown}")
        seen.add(item["id"])
    return intents
