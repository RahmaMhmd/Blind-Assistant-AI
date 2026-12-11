from .dataset import phrasing_file
from .files import read_csv, read_json, settings, write_json
from .normalizer import Normalizer


def apply_review_decisions():
    cfg = settings()
    normalizer = Normalizer.from_settings()
    rows = read_csv(cfg["paths"]["review_decisions"])
    extra_path = cfg["paths"]["extra_negatives"]
    extra = read_json(extra_path)
    cache = {}

    def get_intent(intent_id):
        if intent_id not in cache:
            cache[intent_id] = read_json(phrasing_file(intent_id))
        return cache[intent_id]

    unmatched = []
    counts = {"approve": 0, "drop": 0, "move": 0}
    for idx, row in enumerate(rows, 1):
        src, intent_id, raw = row["source"], row["intent"], row["text"]
        decision, new_intent = row["decision"], row["new_intent"]
        norm = normalizer(raw).text
        if src == "new_negative":
            hit = next((i for i, t in enumerate(extra["items"]) if normalizer(t).text == norm), None)
            if hit is None or intent_id != extra["intent"]:
                unmatched.append((idx, src, intent_id, raw))
                continue
            if decision == "drop":
                extra["items"].pop(hit)
            elif decision == "move":
                item = extra["items"].pop(hit)
                target = get_intent(new_intent)
                if norm not in {normalizer(t).text for t in target["phrasings"]}:
                    target["phrasings"].append(item)
            counts[decision] += 1
            continue
        data = get_intent(intent_id)
        hit = next((i for i, item in enumerate(data["flagged"]) if normalizer(item["text"]).text == norm), None)
        if hit is None:
            unmatched.append((idx, src, intent_id, raw))
            continue
        item = data["flagged"].pop(hit)
        if decision == "approve":
            if norm not in {normalizer(t).text for t in data["phrasings"]}:
                data["phrasings"].append(item["text"])
        elif decision == "move":
            target = get_intent(new_intent)
            if norm not in {normalizer(t).text for t in target["phrasings"]}:
                target["phrasings"].append(item["text"])
        counts[decision] += 1

    if unmatched:
        raise RuntimeError(f"unmatched review rows: {unmatched}")
    extra["state"] = "confident"
    write_json(extra_path, extra, indent=1)
    for intent_id, data in cache.items():
        write_json(phrasing_file(intent_id), data, indent=1)
    return counts, len(rows)
