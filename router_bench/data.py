import csv
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image


@dataclass
class Row:
    id: str
    question: str
    image: Path | None
    expected_action: str
    expected_feature: str = ""
    expected_answers: list[str] = field(default_factory=list)
    safety_critical: bool = False


def find_csv(base: Path, name: str) -> Path:
    found = sorted(Path(base).rglob(name))
    if not found:
        raise FileNotFoundError(f"no {name} inside {base}")
    return found[0]


def parse_row(item: dict, folder: Path, cfg: dict) -> Row:
    image = (item.get("image_path") or "").strip()
    answers = [a.strip() for a in (item.get("expected_answers") or "").split(cfg["answers_separator"])]
    safety = (item.get("safety_critical") or "").strip().lower() in cfg["yes_values"]
    return Row(item["id"], item["question"].strip(), folder / image if image else None,
               item["expected_action"].strip(), (item.get("expected_feature") or "").strip(),
               [a for a in answers if a], safety)


def load_rows(csv_path: Path, cfg: dict) -> list[Row]:
    with open(csv_path, encoding="utf-8-sig", newline="") as handle:
        return [parse_row(item, csv_path.parent, cfg) for item in csv.DictReader(handle)]


def load_image(path: Path | None, max_side: int) -> Image.Image | None:
    if path is None:
        return None
    image = Image.open(path).convert("RGB")
    image.thumbnail((max_side, max_side))
    return image
