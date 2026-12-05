import platform
import re
import subprocess
from datetime import date
from importlib import metadata
from pathlib import Path

PACKAGES = ("faster-whisper", "ctranslate2", "jiwer")
GPU_QUERY = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
DVC_MD5 = re.compile(r"md5:\s*([0-9a-f]+)")


def gpu_name() -> str:
    try:
        out = subprocess.run(GPU_QUERY, capture_output=True, text=True, timeout=10, check=True)
        return out.stdout.strip() or "none detected"
    except (OSError, subprocess.SubprocessError):
        return "none detected"


def package_versions() -> dict:
    found = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = "not installed"
    return found


def dataset_revision(testset: str, root: Path = Path("data/eval")) -> str:
    pointer = root / f"{testset}.dvc"
    match = DVC_MD5.search(pointer.read_text(encoding="utf-8")) if pointer.is_file() else None
    return match.group(1) if match else "unknown"


def build_card(model: str, testset: str, condition: str, count: int, groups: int, device: str) -> dict:
    return {
        "machine": platform.platform(), "cpus": platform.machine(), "gpu": gpu_name(),
        "python": platform.python_version(), "packages": package_versions(), "model": model,
        "device_setting": device, "testset": testset, "dataset_dvc_md5": dataset_revision(testset), "condition": condition,
        "n": count, "groups": groups, "date": date.today().isoformat(),
        "metric": "corpus WER and CER after the repository normalizer, bootstrap by group",
    }
