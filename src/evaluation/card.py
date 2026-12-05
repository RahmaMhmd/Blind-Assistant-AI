from datetime import datetime, timezone
import hashlib
import importlib
from pathlib import Path
import platform
import subprocess

from .config import REPO_ROOT, load_config

METRIC_DEFINITIONS = {
    "speech_recognition": "WER and CER via jiwer after configs/evaluation.yaml default Arabic normalization",
    "ocr": "WER and CER via jiwer after configs/evaluation.yaml ocr normalization (keeps punctuation)",
    "image_classification": "Top-1 accuracy and per-class recall",
    "intent_classification": "Top-1 intent accuracy and per-class recall",
    "object_detection": "COCO-style mAP@0.50 and mAP@0.50:0.95",
    "keyword_spotting": "Wake-phrase recall and negative-clip false alarm rate",
    "scene_description": "Normalized Arabic token F1 and exact match",
}
LOCK_MAP = {
    "currency_test": "data/locks/currency.json",
    "ocr_eval": "data/locks/ocr-text.json",
    "egyptian_asr": "data/locks/voice-commands.json",
}
RUNTIME_PACKAGES = {
    "onnx_detector": "onnxruntime",
    "onnx_classifier": "onnxruntime",
    "paddle_recognizer": "paddleocr",
    "whisper": "transformers",
    "camelbert": "transformers",
    "scene_vlm": "transformers",
}


def git_commit_sha(root: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(root or REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _dataset_lock_hash(testset: str, manifest_sha256: str = "") -> str:
    rel = LOCK_MAP.get(testset)
    if rel and (REPO_ROOT / rel).is_file():
        return hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
    return manifest_sha256 or "untracked"


def _runtime_version(adapter_name: str) -> str:
    pkg = RUNTIME_PACKAGES.get(adapter_name)
    if not pkg:
        return adapter_name
    try:
        mod = importlib.import_module(pkg)
        return f"{pkg}=={getattr(mod, '__version__', 'installed')}"
    except Exception:
        return pkg


def build_result_card(
    model: str,
    testset: str,
    task: str,
    sample_size: int,
    manifest_sha256: str = "",
    condition: str = "default (local CPU, offline)",
    model_version: str | None = None,
    runtime_version: str | None = None,
) -> dict:
    models = load_config().get("models", {})
    spec = models.get(model, {})
    adapter = spec.get("adapter", "external")
    params = spec.get("params", {})
    resolved_version = model_version or str(
        params.get("model_id") or params.get("model_path") or params.get("model_name") or model
    )
    return {
        "device_or_machine": platform.node() or "linux-workstation",
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "model": model,
        "model_version": resolved_version,
        "runtime_version": runtime_version or _runtime_version(adapter),
        "testset": testset,
        "dataset_revision_lock_sha256": _dataset_lock_hash(testset, manifest_sha256),
        "manifest_sha256": manifest_sha256 or None,
        "condition": condition,
        "sample_size": sample_size,
        "metric_definition": METRIC_DEFINITIONS.get(task, task),
        "date": datetime.now(timezone.utc).date().isoformat(),
        "git_commit": git_commit_sha(),
    }
