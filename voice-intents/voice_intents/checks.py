from .bundle import load_context
from .dataset import load_pool, phrasing_file, split
from .files import path, read_csv, read_json, settings
from .script_tools import script_rows

KINDS = {"canonical", "variant", "filler"}


def run_checks():
    cfg = settings()
    normalizer, _, intents = load_context()
    pool = load_pool(intents, normalizer)
    errors = []
    low, high = cfg["limits"]["phrasings_min"], cfg["limits"]["phrasings_max"]
    for intent in intents:
        data = read_json(phrasing_file(intent["id"]))
        if not low <= len(data["phrasings"]) <= high:
            errors.append(f"{intent['id']}: {len(data['phrasings'])} phrasings, need {low} to {high}")
    train, test = split(pool, cfg["split"]["test_fraction"], cfg["split"]["seed"])
    if {item.text for item in train} & {item.text for item in test}:
        errors.append("train and test share a phrasing")
    known = {item.text for item in pool}
    ids = [row["id"] for row in script_rows()]
    errors += ["duplicate script id" for _ in range(len(ids) - len(set(ids)))]
    valid = {item["id"] for item in intents}
    for row in script_rows():
        text = normalizer(row["text"])
        if row["kind"] not in KINDS or row["intent"] not in valid or text.has_latin:
            errors.append(f"bad script row {row['id']}")
        if row["kind"] != "canonical" and text.text in known:
            errors.append(f"script row {row['id']} is already a training phrasing")
    nc_rel = cfg["paths"].get("near_command_script")
    if nc_rel and path(nc_rel).exists():
        for row in read_csv(nc_rel):
            if normalizer(row["text"]).text in known:
                errors.append(f"near_command row {row['id']} is in training pool")
    return errors, len(pool), len(train), len(test)
