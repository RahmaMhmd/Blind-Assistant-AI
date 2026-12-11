from .files import read_json, settings
from .normalizer import Normalizer
from .registry import load_intents
from .slots import load_slots


def load_context():
    normalizer = Normalizer.from_settings()
    slots = load_slots(normalizer)
    intents = load_intents(slots["slots"])
    return normalizer, slots, intents


def model_parts(normalizer, slots, intents):
    cfg = settings()
    replies = read_json(cfg["paths"]["replies"])
    spoken = read_json(cfg["paths"]["spoken_names"])
    spec = read_json(cfg["paths"]["commands"])
    return {
        "version": spec["version"],
        "normalizer": normalizer.rules,
        "features": cfg["features"],
        "intents": [{key: value for key, value in item.items() if key != "synonyms"} for item in intents],
        "slots": slots,
        "replies": {name: [normalizer(word).text for word in words] for name, words in replies.items()},
        "confirm_band": cfg["confirm_band"],
        "spoken_names": spoken,
    }
