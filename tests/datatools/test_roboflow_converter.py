import csv
import json
from pathlib import Path

from PIL import Image
import yaml

from tools.roboflow_to_classification import convert_roboflow_yolo


def _make_yolo_dataset(root: Path):
    (root / "train" / "images").mkdir(parents=True)
    (root / "train" / "labels").mkdir(parents=True)
    (root / "data.yaml").write_text(
        yaml.safe_dump({"names": ["10_polymer", "200_egp", "coin"]}),
        encoding="utf-8",
    )
    for i in range(3):
        img = root / "train" / "images" / f"img_{i}.jpg"
        Image.new("RGB", (200, 200), color=(20, 40, 60)).save(img)
        lbl = root / "train" / "labels" / f"img_{i}.txt"
        lbl.write_text("0 0.5 0.5 0.6 0.6\n2 0.1 0.1 0.1 0.1\n", encoding="utf-8")


def test_converter_crops_and_creates_spot_check(tmp_path: Path):
    src = tmp_path / "rf"
    out = tmp_path / "cls"
    _make_yolo_dataset(src)
    summary = convert_roboflow_yolo(src, out, mode="crop", spot_check=2)
    assert summary["exported"] == 3
    assert summary["spot_check_count"] == 2
    with (out / "manifest.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert all(r["denomination"] == "10" for r in rows)
    assert (out / "spot_check.csv").is_file()
