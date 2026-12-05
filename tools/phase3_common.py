import csv
import json
from pathlib import Path

CONFIG_PATH = "phase3/shared/validation_config.json"
AUDIO_CONFIG_PATH = "phase3/shared/audio_config.json"
COMMENT_PREFIX = "#"


def load_config(path=CONFIG_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_audio_config():
    return load_config(AUDIO_CONFIG_PATH)


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        lines = [line for line in handle if not line.startswith(COMMENT_PREFIX)]
    return list(csv.DictReader(lines))


def write_rows(path, fields, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def expected_intents(cfg):
    kinds = cfg["sheet"]["kinds"]
    names = [row["intent"] for row in read_rows(cfg["paths"]["commands"]) if row["kind"] in kinds]
    return names + [cfg["reject_intent"]]
