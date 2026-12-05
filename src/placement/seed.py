import json
from pathlib import Path

from .build import PLACEMENT_DIR, TEXT_ENCODING, load_sources
from .enums import Placement
from .hashes import FIRST_VERSION_ROLLBACK, load_artifact_entries
from .models import ModelRef

SEED_FILE = PLACEMENT_DIR / "registry_seed.json"

BACKEND_KEY_MAP = {
    "speech_recognition": "stt",
    "ocr": "ocr",
    "object_detection": "object_detection",
    "scene_description": "scene_description",
    "obstacle_detection": "obstacle_detection",
    "currency_recognition": "currency",
    "voice_command": "intent_nlu",
    "image_quality": "image_quality",
    "qr_barcode": "qr_barcode",
    "depth_estimation": "depth_estimation",
    "object_tracking": "object_tracking",
    "keyword_spotter": "keyword_spotter",
    "voice_activity": "voice_activity",
}


def _seed_row(
    feature: str,
    role: str,
    ref: ModelRef,
    entries: dict[str, tuple[Path, str]],
) -> dict:
    item = entries.get(ref.name)
    has_local_file = bool(item and item[0].is_file())
    artifact_uri = item[1] if has_local_file else None
    artifact_sha256 = ref.sha256 if has_local_file else None
    version = (ref.version or "0.1.0")[:32]

    rb = ref.rollback_target
    if not rb or rb == FIRST_VERSION_ROLLBACK or rb.startswith(f"{ref.name}@"):
        rollback_id = None
    else:
        rollback_id = rb

    status = "draft" if (artifact_sha256 and artifact_uri) else "planned"
    deployment_target = "mobile" if ref.placement is Placement.LOCAL else "cloud"

    return {
        "model_key": f"{BACKEND_KEY_MAP.get(feature, feature)}-{role}",
        "backend_seed_key": BACKEND_KEY_MAP.get(feature),
        "display_name": ref.name,
        "task_family": feature,
        "role": role,
        "version": version,
        "artifact_sha256": artifact_sha256,
        "artifact_uri": artifact_uri,
        "runtime": ref.runtime.value[:32],
        "deployment_target": deployment_target,
        "license": ref.license.name[:64],
        "model_card_uri": ref.license.source_url,
        "rollback_target_version_id": rollback_id,
        "status": status,
    }


def export_registry_seed(root: Path = Path(".")) -> Path:
    placement = load_sources(root)
    entries = load_artifact_entries(root)
    rows = []
    for feature, entry in placement.features.items():
        rows.append(_seed_row(feature, "primary", entry.primary, entries))
        if entry.fallback:
            rows.append(_seed_row(feature, "fallback", entry.fallback, entries))

    out_path = root / SEED_FILE
    out_path.write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n",
        encoding=TEXT_ENCODING,
    )
    return out_path
