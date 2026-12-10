import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def path(relative):
    return ROOT / relative


def read_json(relative):
    with path(relative).open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(relative, data, indent=None):
    target = path(relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    separators = (",", ":") if indent is None else None
    with target.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=indent, separators=separators)


def read_csv(relative):
    with path(relative).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(relative, rows, columns):
    target = path(relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_text(relative, text):
    target = path(relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def settings():
    return read_json("config/settings.json")
