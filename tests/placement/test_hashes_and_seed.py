import json
from pathlib import Path
import re

from src.placement.cli import main
from src.placement.hashes import FIRST_VERSION_ROLLBACK, sha256_of

ROOT = Path(__file__).resolve().parents[2]


def test_seed_rows_satisfy_backend_registry_rules():
    seed = json.loads((ROOT / "placement" / "registry_seed.json").read_text(encoding="utf-8"))
    assert len(seed) >= 12
    for row in seed:
        assert len(row["version"]) <= 32
        assert len(row["runtime"]) <= 32
        assert len(row["license"]) <= 64
        assert row["deployment_target"] in {"cloud", "mobile"}
        assert row["status"] in {"planned", "draft"}
        if row["status"] != "planned":
            assert re.fullmatch(r"^[0-9a-f]{64}$", row["artifact_sha256"] or "")
            assert row["artifact_uri"]
        assert row["rollback_target_version_id"] != f"{row['display_name']}@{row['version']}"


def test_hashes_and_seed_on_temp_copy(tmp_path: Path):
    src_feat = ROOT / "placement" / "features"
    dst_feat = tmp_path / "placement" / "features"
    dst_feat.mkdir(parents=True)
    for f in src_feat.glob("*.json"):
        (dst_feat / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")

    # Create one dummy artifact matching LOCAL_ARTIFACT_MAP
    dummy_tflite = tmp_path / "models" / "litert" / "efficientdet_lite0_int8.tflite"
    dummy_tflite.parent.mkdir(parents=True)
    dummy_tflite.write_bytes(b"tflite-demo")

    assert main(["hashes"], tmp_path) == 0
    assert main(["build"], tmp_path) == 0
    assert main(["check"], tmp_path) == 0
    assert main(["seed"], tmp_path) == 0

    obs = json.loads((dst_feat / "obstacle_detection.json").read_text(encoding="utf-8"))
    assert obs["primary"]["sha256"] == sha256_of(dummy_tflite)
    assert obs["primary"]["rollbackTarget"] == FIRST_VERSION_ROLLBACK

    seed = json.loads((tmp_path / "placement" / "registry_seed.json").read_text(encoding="utf-8"))
    obs_row = next(r for r in seed if r["display_name"] == "efficientdet-lite0-int8")
    assert obs_row["status"] == "draft"
    assert obs_row["deployment_target"] == "mobile"
