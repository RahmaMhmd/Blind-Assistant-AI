import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml

from src.imagequality.calibration import calibrate


def main():
    cfg = yaml.safe_load((ROOT / "configs" / "image_quality.yaml")
                         .read_text(encoding="utf-8"))["image_quality"]
    calibrate(
        manifest=ROOT / cfg["manifest"],
        image_dir=ROOT / cfg["image_dir"],
        long_side=cfg["long_side"],
        labels=cfg["labels"],
        test_size=cfg["test_size"],
        seed=cfg["random_seed"],
        thresholds_path=ROOT / cfg["thresholds_path"],
        report_dir=ROOT / cfg["output_dir"],
    )


if __name__ == "__main__":
    main()