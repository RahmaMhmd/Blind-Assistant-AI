import csv
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .metrics import normalize

HERE = Path(__file__).parent


def load_config() -> dict:
    return json.loads((HERE / "config.json").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Item:
    id: str
    image: Path
    source: str
    language: str
    text: str
    kind: str


def extract(home: Path, kind: str, cfg: dict) -> Path:
    target = Path("ocr_" + kind)
    zipfile.ZipFile(home / cfg["zips"][kind]).extractall(target)
    return next(target.rglob(cfg["manifest"])).parent


def load_items(folder: Path, kind: str, cfg: dict) -> list[Item]:
    with open(folder / cfg["manifest"], encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    items = [Item(r["id"], folder / r["image"], r["source"], r["language"], r["text"], kind) for r in rows]
    return drop_copies(items, cfg)


def drop_copies(items: list[Item], cfg: dict) -> list[Item]:
    """Some image_test photos are the same as EvArEST photos so they are counted once"""
    seen = {normalize(i.text) for i in items if i.source == cfg["keep_first_source"]}
    return [i for i in items if not (i.source == cfg["drop_copies_from"] and normalize(i.text) in seen)]
