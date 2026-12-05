import csv
import random
from pathlib import Path

from PIL import Image
import yaml


def normalize_label(raw_name: str, mapping: dict) -> str | None:
    key = raw_name.strip().lower().replace(" ", "_")
    if key in mapping.get("ignore_classes", []):
        return None
    if key in mapping.get("aliases", {}):
        return mapping["aliases"][key]
    for canon in mapping.get("canonical_classes", []):
        if key == canon:
            return canon
    return None


def load_class_names(data_yaml: Path) -> list[str]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = cfg["names"]
    return [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)


def parse_yolo_boxes(label_path: Path, names: list[str], mapping: dict) -> list[tuple]:
    boxes = []
    for ln in label_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) < 5:
            continue
        cls_idx = int(parts[0])
        raw_cls = names[cls_idx] if cls_idx < len(names) else str(cls_idx)
        canon = normalize_label(raw_cls, mapping)
        if canon is None:
            continue
        cx, cy, w, h = map(float, parts[1:5])
        boxes.append((canon, raw_cls, cx, cy, w, h))
    return boxes


def crop_boxes(img_path: Path, boxes: list[tuple], img_out_dir: Path, seq: int) -> tuple[list[dict], int, int]:
    rows: list[dict[str, str]] = []
    skipped = 0
    with Image.open(img_path) as img:
        rgb = img.convert("RGB")
        iw, ih = rgb.size
        for canon, raw_cls, cx, cy, w, h in boxes:
            x1, y1 = max(0, int((cx - 0.5 * w) * iw)), max(0, int((cy - 0.5 * h) * ih))
            x2, y2 = min(iw, int((cx + 0.5 * w) * iw)), min(ih, int((cy + 0.5 * h) * ih))
            if x2 - x1 < 16 or y2 - y1 < 16:
                skipped += 1
                continue
            seq += 1
            out_name = f"ext_{seq:05d}.jpg"
            rgb.crop((x1, y1, x2, y2)).save(img_out_dir / out_name, quality=95)
            rows.append({
                "file": out_name,
                "denomination": canon,
                "raw_class": raw_cls,
                "source_file": img_path.name,
                "mode": "crop",
            })
    return rows, seq, skipped


def write_outputs(out_dir: Path, manifest_rows: list[dict], spot_check: int, seed: int) -> int:
    with (out_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["file", "denomination", "raw_class", "source_file", "mode"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    spot_rows = list(manifest_rows)
    random.Random(seed).shuffle(spot_rows)
    spot_rows = spot_rows[:spot_check]
    fields = ["file", "denomination", "raw_class", "source_file", "human_verified_denomination", "is_correct", "notes"]
    with (out_dir / "spot_check.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for r in spot_rows:
            writer.writerow({
                "file": r["file"],
                "denomination": r["denomination"],
                "raw_class": r["raw_class"],
                "source_file": r["source_file"],
                "human_verified_denomination": "",
                "is_correct": "",
                "notes": "",
            })
    return len(spot_rows)
