import json
from pathlib import Path

CONFIG_FILE = Path(__file__).with_name("config.json")


def load_settings(path: Path = CONFIG_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
