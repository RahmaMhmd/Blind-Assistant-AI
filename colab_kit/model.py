import json
from pathlib import Path

from .panel import Panel
from .settings import load_settings
from .shell import run


def serving_card(entry: dict, version: str) -> dict:
    return {"name": entry["name"], "version": version}


def convert_command(entry: dict, cfg: dict, target: Path) -> list[str]:
    return ["ct2-transformers-converter", "--model", entry["hub_id"], "--output_dir", str(target),
               "--quantization", cfg["quantization"], "--copy_files", *cfg["copy_files"]]


def ensure_model(key: str, root: Path, panel: Panel) -> Path:
    cfg = load_settings()
    entry = cfg["models"][key]
    target = root / cfg["ct2_root"] / entry["name"]
    if not target.exists():
        run(convert_command(entry, cfg, target), panel, f"convert {entry['name']}", cwd=root)
    card = target / "serving_card.json"
    card.write_text(json.dumps(serving_card(entry, cfg["serving_version"])), encoding="utf-8")
    return target
