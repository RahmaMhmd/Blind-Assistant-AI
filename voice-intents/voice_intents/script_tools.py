from .bundle import load_context
from .dataset import extra_negatives, phrasing_file
from .files import path, read_csv, read_json, settings, write_csv, write_text


def script_rows():
    return read_csv(settings()["paths"]["script"])


def write_script_files():
    cfg = settings()
    rows = script_rows()
    manifest = [
        {"id": row["id"], "expected_text": row["text"], "expected_intent": row["intent"],
         "wav_file": cfg["script"]["wav_pattern"].format(id=row["id"])}
        for row in rows
    ]
    write_csv(cfg["paths"]["manifest_template"], manifest, cfg["manifest_columns"])
    header = path(cfg["paths"]["script_header"]).read_text(encoding="utf-8")
    lines = [f"{row['id']}. {row['text']}" for row in rows]
    write_text(cfg["paths"]["script_md"], header + "\n".join(lines) + "\n")
    return len(rows)


def write_review_sheet():
    _, _, intents = load_context()
    extra = extra_negatives()
    rows = []
    for intent in intents:
        data = read_json(phrasing_file(intent["id"]))
        rows += [{"intent": intent["id"], "state": "confident", "text": text, "note": ""} for text in data["phrasings"]]
        rows += [{"intent": intent["id"], "state": "flagged", "text": item["text"], "note": item["note"]}
                 for item in data["flagged"]]
        if extra and extra["intent"] == intent["id"]:
            state = extra.get("state", "flagged")
            note = "" if state == "confident" else extra["note"]
            rows += [{"intent": intent["id"], "state": state, "text": text, "note": note}
                     for text in extra["items"]]
    columns = ["intent", "state", "text", "note"]
    write_csv(settings()["paths"]["review_sheet"], rows, columns)
    return len(rows)
