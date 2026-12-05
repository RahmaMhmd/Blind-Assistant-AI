import hashlib
import json
from datetime import date
from pathlib import Path

MARKER_DIR = Path("phase3/b/test_runs")


class LockedSetReused(RuntimeError):
    pass


def lock_hash(lock_path: Path) -> str:
    return hashlib.sha256(lock_path.read_bytes()).hexdigest()


def claim_test_set(model: str, testset: str, marker_dir: Path = MARKER_DIR) -> Path:
    """a locked test set is scored once so the marker is written before any scoring"""
    marker = marker_dir / f"{model}__{testset}.json"
    if marker.exists():
        raise LockedSetReused(f"{testset} was already scored for {model}")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"date": date.today().isoformat()}), encoding="utf-8")
    return marker
