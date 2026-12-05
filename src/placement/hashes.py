from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from .build import PLACEMENT_DIR, SOURCE_DIR, TEXT_ENCODING

DEFAULT_VERSION_PREFIX = "0.1.0"
FIRST_VERSION_ROLLBACK = "none (first version)"
ARTIFACTS_FILE = PLACEMENT_DIR / "artifacts.json"

LOCAL_ARTIFACT_MAP: dict[str, str] = {
    "mobilenetv3-large-egp-int8": "models/onnx_int8/mobilenetv3_large_egp_int8.onnx",
    "mobilenetv3-large-egp-fp16": "models/onnx_fp16/mobilenetv3_large_egp_fp16.onnx",
    "mobilenetv3-large-egp-fp32": "models/onnx_fp32/mobilenetv3_large_egp_fp32.onnx",
    "dfine-small-int8": "models/onnx_int8/dfine_small_int8.onnx",
    "dfine-small-egp-currency-int8": "models/onnx_int8/dfine_small_int8.onnx",
    "dfine-small-obstacles-int8": "models/onnx_int8/dfine_small_int8.onnx",
    "rtdetrv2-r18-cloud": "models/onnx_int8/rtdetrv2_r18_int8.onnx",
    "efficientdet-lite0-int8": "models/litert/efficientdet_lite0_int8.tflite",
}


def load_artifact_entries(root: Path) -> dict[str, tuple[Path, str]]:
    cfg = root / ARTIFACTS_FILE
    if cfg.is_file():
        raw = json.loads(cfg.read_text(encoding=TEXT_ENCODING))
        out: dict[str, tuple[Path, str]] = {}
        for name, item in raw.items():
            p = Path(item["path"])
            resolved = p if p.is_absolute() else (root / p)
            out[name] = (resolved, item["uri"])
        return out
    return {name: (root / rel, rel) for name, rel in LOCAL_ARTIFACT_MAP.items()}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _default_version(today: str) -> str:
    return f"{DEFAULT_VERSION_PREFIX}-{today.replace('-', '')}"[:32]


def _update_ref(ref: dict, entries: dict[str, tuple[Path, str]], today: str) -> bool:
    changed = False
    name = ref["name"]
    item = entries.get(name)
    if item and item[0].is_file():
        artifact = item[0]
        digest = sha256_of(artifact)
        size_mb = round(artifact.stat().st_size / (1024 * 1024), 2)
        if ref.get("sha256") != digest:
            ref["sha256"] = digest
            changed = True
        if ref.get("sizeMb") != size_mb:
            ref["sizeMb"] = size_mb
            changed = True
        if not ref.get("version") or len(str(ref["version"])) > 32:
            ref["version"] = _default_version(today)
            changed = True
    else:
        if ref.get("sha256") is not None:
            ref["sha256"] = None
            changed = True
        if ref.get("version") and str(ref["version"]).startswith(f"{DEFAULT_VERSION_PREFIX}-"):
            ref["version"] = None
            changed = True

    rb = ref.get("rollbackTarget")
    own_prefix = f"{name}@"
    if rb is None or (isinstance(rb, str) and rb.startswith(own_prefix)):
        ref["rollbackTarget"] = FIRST_VERSION_ROLLBACK
        changed = True

    return changed


def update_feature_hashes(root: Path = Path("."), today: str | None = None) -> list[str]:
    date_str = today or datetime.now(timezone.utc).date().isoformat()
    entries = load_artifact_entries(root)
    updated_files: list[str] = []
    for path in sorted((root / SOURCE_DIR).glob("*.json")):
        raw = json.loads(path.read_text(encoding=TEXT_ENCODING))
        changed = _update_ref(raw["primary"], entries, date_str)
        if raw.get("fallback"):
            changed = _update_ref(raw["fallback"], entries, date_str) or changed
        if changed:
            path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding=TEXT_ENCODING)
            updated_files.append(path.name)
    return updated_files
