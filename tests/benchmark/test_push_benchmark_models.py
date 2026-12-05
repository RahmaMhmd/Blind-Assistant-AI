import json
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from tools.push_benchmark_models import (
    DEFAULT_CONFIG,
    check_one_adb_device,
    collect_expected_files,
    push_models,
)

ROOT = Path(__file__).resolve().parents[2]


def test_benchmark_push_config_paths_are_relative():
    cfg = yaml.safe_load((ROOT / DEFAULT_CONFIG).read_text(encoding="utf-8"))
    assert not Path(cfg["benchmark_config"]).is_absolute()
    assert cfg["device_files_dir"].startswith("/sdcard/Android/data/")
    bench = json.loads((ROOT / cfg["benchmark_config"]).read_text(encoding="utf-8"))
    expected = collect_expected_files(bench)
    assert "dfine_small_int8.onnx" in expected
    assert expected.count("silero_vad.onnx") == 1
    for spec in cfg["sources"].values():
        assert not Path(spec["local_path"]).is_absolute()
        assert not Path(spec["dvc_target"]).is_absolute()


def test_check_one_adb_device_rejects_zero_or_multiple():
    with patch("shutil.which", return_value="/usr/bin/adb"):
        with patch("subprocess.check_output", return_value="List of devices attached\n\n"):
            with pytest.raises(RuntimeError, match="expected exactly 1"):
                check_one_adb_device("adb")
        with patch("subprocess.check_output", return_value="List of devices attached\na\tdevice\nb\tdevice\n"):
            with pytest.raises(RuntimeError, match="expected exactly 1"):
                check_one_adb_device("adb")
        with patch("subprocess.check_output", return_value="List of devices attached\nabc123\tdevice\n"):
            assert check_one_adb_device("adb") == "abc123"


def test_push_models_list_and_skip_missing(tmp_path: Path, capsys):
    bench = {"onnxModels": [{"name": "a", "file": "a.onnx"}, {"name": "b", "file": "b.onnx"}]}
    (tmp_path / "bench.json").write_text(json.dumps(bench), encoding="utf-8")
    (tmp_path / "a.onnx").write_bytes(b"1234")
    cfg = {
        "benchmark_config": "bench.json",
        "device_files_dir": "/sdcard/Android/data/com.blindassistant.benchmark/files",
        "dvc_bin": "dvc",
        "adb_bin": "adb",
        "sources": {"a.onnx": {"local_path": "a.onnx", "dvc_target": "a.dvc"}},
    }
    (tmp_path / "push.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert push_models(Path("push.yaml"), tmp_path, list_only=True) == 0
    out = capsys.readouterr().out
    assert "a.onnx | a.dvc | present" in out
    assert "b.onnx | none | no_source" in out

    with patch("tools.push_benchmark_models.check_one_adb_device", return_value="dev1"), \
         patch("subprocess.check_call") as mock_call:
        with pytest.raises(RuntimeError, match="missing model files"):
            push_models(Path("push.yaml"), tmp_path, skip_missing=False)
        assert push_models(Path("push.yaml"), tmp_path, skip_missing=True) == 0
        assert mock_call.call_count == 2
