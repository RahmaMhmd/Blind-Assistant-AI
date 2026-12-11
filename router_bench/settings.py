import json
from pathlib import Path

HERE = Path(__file__).parent


def load_settings(path: Path = HERE / "config.json") -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_features(cfg: dict) -> dict:
    return json.loads((HERE / cfg["features_file"]).read_text(encoding="utf-8"))


def system_prompt(cfg: dict) -> str:
    lines = [f"- {name}: {text}" for name, text in load_features(cfg).items()]
    template = (HERE / cfg["prompt_file"]).read_text(encoding="utf-8")
    return template.replace("<<FEATURES>>", "\n".join(lines)).replace("<<LANGUAGE>>", cfg["answer_language"])
