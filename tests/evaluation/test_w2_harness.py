import csv
import json
from pathlib import Path
import shutil

import pytest

pytest.importorskip("jiwer")

from src.evaluation.__main__ import main
from src.evaluation.acceptance import FAIL, NOT_EVALUATED, PASS, evaluate_acceptance
from src.evaluation.adapters.tesseract_ocr import TesseractOcrAdapter
from src.evaluation.report import export_errors_csv, summarize, summarize_slices
from src.evaluation.runner import Row, RunResult
from src.evaluation.testset import load_evalset


def test_grouped_bootstrap_ci_and_slicing():
    rows = [
        Row("s1", "5", "5", 0.1, group="g1", metadata={"condition": "good"}),
        Row("s2", "5", "5", 0.1, group="g1", metadata={"condition": "good"}),
        Row("s3", "10", "5", 0.1, group="g2", metadata={"condition": "dim"}),
        Row("s4", "20", "20", 0.1, group="g3", metadata={"condition": "good"}),
        Row("s5", "20", "20", 0.1, group="g4", metadata={"condition": "dim"}),
    ]
    res = RunResult("m", "currency_test", "image_classification", rows)
    summary = summarize(res, n_resamples=200, seed=7)
    assert summary["ci_method"] == "group_bootstrap_200"
    lo, hi = summary["ci"]["accuracy"]
    assert 0.0 <= lo <= summary["accuracy"] <= hi <= 1.0
    assert summary["per_class_recall"]["5"] == pytest.approx(2 / 3, abs=0.001)
    assert summary["per_class_recall"]["20"] == 1.0
    slices = summarize_slices(res, "condition", n_resamples=50, seed=7)
    assert set(slices) == {"good", "dim"}
    assert slices["good"]["accuracy"] == 1.0 and slices["dim"]["accuracy"] == 0.5


def test_acceptance_never_passes_without_ci():
    assert evaluate_acceptance({"task": "ocr", "samples": 10, "cer": 0.01}) == FAIL
    assert evaluate_acceptance({"task": "ocr", "samples": 10, "cer": 0.01, "ci": {"cer": [0.005, 0.02]}}) == PASS
    assert evaluate_acceptance({"task": "ocr", "samples": 10, "cer": 0.25, "ci": {"cer": [0.20, 0.30]}}) == FAIL
    assert evaluate_acceptance({"task": "unknown_task", "samples": 10}) == NOT_EVALUATED


def test_errors_csv_exports_worst_20(tmp_path: Path):
    rows = [Row(f"id_{i:02d}", "wrong" if i < 25 else "ok", "ok", 0.01 * i) for i in range(30)]
    res = RunResult("m", "t", "speech_recognition", rows)
    out = export_errors_csv(res, tmp_path / "errors.csv", limit=20)
    with out.open(encoding="utf-8") as f:
        exported = list(csv.DictReader(f))
    assert len(exported) == 20
    assert all(r["prediction"] == "wrong" for r in exported)


def test_import_result_and_bundle_outputs(tmp_path: Path):
    payload = {
        "model": "qari-ocr-v0.3",
        "testset": "ocr_eval",
        "task": "ocr",
        "condition": "colab T4 GPU",
        "rows": [
            {"id": "a", "reference": "مصر", "output": "مصر", "seconds": 0.4, "metadata": {"language": "ar"}},
            {"id": "b", "reference": "hello", "output": "helo", "seconds": 0.5, "metadata": {"language": "en"}},
        ],
    }
    in_json = tmp_path / "ext.json"
    in_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    out_dir = tmp_path / "bundle"
    assert main(["import-result", str(in_json), "--slice-by", "language", "--output-dir", str(out_dir)]) == 0
    result_doc = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert "ci" in result_doc["summary"] and set(result_doc["slices"]) == {"ar", "en"}
    assert result_doc["result_card"]["sample_size"] == 2
    assert (out_dir / "report.md").is_file() and (out_dir / "errors.csv").is_file()


def test_load_evalset_extracts_group_and_metadata(tmp_path: Path):
    folder = tmp_path / "demo"
    folder.mkdir()
    img = folder / "ocr-text_b01_g007_001.jpg"
    img.write_bytes(b"x")
    (folder / "manifest.json").write_text(
        json.dumps({"task": "ocr", "samples": [{"id": "o1", "file": img.name, "reference": "تازة", "language": "ar"}]}),
        encoding="utf-8",
    )
    ev = load_evalset("demo", root=tmp_path)
    assert ev.samples[0].group == "g007" and ev.samples[0].metadata["language"] == "ar"


def test_tesseract_adapter_missing_binary_raises_cleanly(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="tesseract binary not installed"):
        TesseractOcrAdapter("t", "ocr")
