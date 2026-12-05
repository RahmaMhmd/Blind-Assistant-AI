import argparse
import json
from pathlib import Path
import shutil
import sys

from tools.roboflow_io import crop_boxes, load_class_names, parse_yolo_boxes, write_outputs

DEFAULT_MAP_PATH = Path("data/mappings/roboflow_currency_map.json")


def convert_roboflow_yolo(
    src_dir: Path,
    out_dir: Path,
    *,
    mode: str = "crop",
    map_path: Path = DEFAULT_MAP_PATH,
    spot_check: int = 30,
    seed: int = 42,
) -> dict:
    data_yaml = src_dir / "data.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(f"missing data.yaml in {src_dir}")
    mapping = json.loads(map_path.read_text(encoding="utf-8"))
    names = load_class_names(data_yaml)

    img_out_dir = out_dir / "images"
    img_out_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, str]] = []
    skipped = 0
    seq = 0

    image_files = sorted(
        p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    for img_path in image_files:
        if "labels" in img_path.parts:
            continue
        label_path = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
        if not label_path.is_file():
            skipped += 1
            continue
        boxes = parse_yolo_boxes(label_path, names, mapping)
        if not boxes:
            skipped += 1
            continue

        if mode == "whole":
            if len({b[0] for b in boxes}) != 1:
                skipped += 1
                continue
            seq += 1
            out_name = f"ext_{seq:05d}{img_path.suffix.lower()}"
            shutil.copy2(img_path, img_out_dir / out_name)
            manifest_rows.append({
                "file": out_name,
                "denomination": boxes[0][0],
                "raw_class": boxes[0][1],
                "source_file": img_path.name,
                "mode": "whole",
            })
        elif mode == "crop":
            rows, seq, crop_skip = crop_boxes(img_path, boxes, img_out_dir, seq)
            manifest_rows.extend(rows)
            skipped += crop_skip
        else:
            raise ValueError(f"unsupported mode: {mode}")

    spot_count = write_outputs(out_dir, manifest_rows, spot_check, seed)
    return {"exported": len(manifest_rows), "skipped": skipped, "spot_check_count": spot_count, "out_dir": str(out_dir)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python tools/roboflow_to_classification.py")
    parser.add_argument("src_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--mode", choices=["crop", "whole"], default="crop")
    parser.add_argument("--map", default=str(DEFAULT_MAP_PATH))
    parser.add_argument("--spot-check", type=int, default=30)
    args = parser.parse_args(argv)
    try:
        summary = convert_roboflow_yolo(
            Path(args.src_dir),
            Path(args.out_dir),
            mode=args.mode,
            map_path=Path(args.map),
            spot_check=args.spot_check,
        )
        print(json.dumps(summary, indent=2))
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
