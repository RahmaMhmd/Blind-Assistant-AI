import random
from collections import defaultdict
from typing import NamedTuple

from .files import path, read_json, settings


class Example(NamedTuple):
    text: str
    raw: str
    intent: str


def phrasing_file(intent_id):
    return f"{settings()['paths']['phrasings_dir']}/{intent_id}.json"


def extra_negatives():
    rel = settings()["paths"].get("extra_negatives")
    if rel and path(rel).exists():
        return read_json(rel)
    return None


def load_pool(intents, normalizer):
    pool = {}
    extra = extra_negatives()
    for intent in intents:
        raws = read_json(phrasing_file(intent["id"]))["phrasings"] + list(intent["synonyms"])
        if extra and extra["intent"] == intent["id"]:
            raws = raws + list(extra["items"])
        for raw in raws:
            result = normalizer(raw)
            if not result.text or result.has_latin:
                raise ValueError(f"bad phrasing in {intent['id']}: {raw!r}")
            owner = pool.get(result.text)
            if owner and owner.intent != intent["id"]:
                raise ValueError(f"{raw!r} is in both {owner.intent} and {intent['id']}")
            pool.setdefault(result.text, Example(result.text, raw, intent["id"]))
    return list(pool.values())


def split(examples, fraction, seed):
    grouped = defaultdict(list)
    for example in examples:
        grouped[example.intent].append(example)
    rng = random.Random(seed)
    train, test = [], []
    for intent_id in sorted(grouped):
        items = sorted(grouped[intent_id], key=lambda item: item.text)
        rng.shuffle(items)
        cut = max(1, round(len(items) * fraction))
        test += items[:cut]
        train += items[cut:]
    return train, test
