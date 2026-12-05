import json
from pathlib import Path

import pytest
import yaml

from tools.fetch_voice_models import DEFAULT_CONFIG, expected_sha256, fetch_models, sha256_file

ROOT = Path(__file__).resolve().parents[2]


def test_model_downloads_config_matches_placement():
    cfg = yaml.safe_load((ROOT / DEFAULT_CONFIG).read_text(encoding="utf-8"))
    placement = json.loads((ROOT / cfg["placement_file"]).read_text(encoding="utf-8"))
    assert set(cfg["models"]) == {"omnilingual-asr-ctc-300m-int8", "whisper-large-v3-turbo"}
    for spec in cfg["models"].values():
        assert len(expected_sha256(placement, spec)) == 64
        assert not Path(spec["output_dir"]).is_absolute()
    vc = cfg["datasets"]["voice-commands"]
    assert vc["repo_id"] == "MAdel121/arabic-egy-cleaned"
    assert len(vc["revision"]) == 40
    assert len(vc["parquet_sha256"]) == 64
    assert vc["license"] == "not verified"
    assert vc["usage"] == "internal testing only"
    assert not Path(vc["output_dir"]).is_absolute()


def test_verify_only_passes_when_sha256_matches(tmp_path: Path):
    artifact = tmp_path / "models" / "demo" / "model.bin"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"demo-weights")
    digest = sha256_file(artifact)
    (tmp_path / "placement.json").write_text(
        json.dumps({"features": {"speech_recognition": {"primary": {"sha256": digest}}}}),
        encoding="utf-8",
    )
    cfg = {
        "placement_file": "placement.json",
        "models": {
            "demo-model": {
                "placement_feature": "speech_recognition",
                "placement_role": "primary",
                "kind": "tar_bz2",
                "output_dir": "models/demo",
                "artifact_file": "model.bin",
            }
        },
    }
    cfg_path = tmp_path / "downloads.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert fetch_models(cfg_path.relative_to(tmp_path), tmp_path, verify_only=True) == ["demo-model: ok"]

    artifact.write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        fetch_models(cfg_path.relative_to(tmp_path), tmp_path, verify_only=True)


def test_verify_only_dataset_checks_manifest_and_lock(tmp_path: Path):
    wav = tmp_path / "data" / "raw" / "vc" / "clip1.wav"
    wav.parent.mkdir(parents=True)
    wav.write_bytes(b"RIFFdemo")
    (tmp_path / "manifest.csv").write_text("file,transcript\nclip1.wav,hello\n", encoding="utf-8")
    (tmp_path / "lock.json").write_text(json.dumps({"entries": {"clip1.wav": sha256_file(wav)}}), encoding="utf-8")
    (tmp_path / "placement.json").write_text(json.dumps({"features": {}}), encoding="utf-8")
    cfg = {
        "placement_file": "placement.json",
        "models": {},
        "datasets": {
            "vc": {
                "kind": "hf_parquet_wav",
                "manifest_file": "manifest.csv",
                "lock_file": "lock.json",
                "output_dir": "data/raw/vc",
            }
        },
    }
    cfg_path = tmp_path / "downloads.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert fetch_models(cfg_path.relative_to(tmp_path), tmp_path, verify_only=True) == ["vc: ok"]

    wav.write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        fetch_models(cfg_path.relative_to(tmp_path), tmp_path, verify_only=True)
