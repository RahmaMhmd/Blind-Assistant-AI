from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

from data_tools.naming import parse_name

from .config import REPO_ROOT, load_config

MANIFEST_NAME = "manifest.json"
CORE_KEYS = frozenset({"id", "file", "reference"})


@dataclass(frozen=True)
class Sample:
    id: str
    path: Path
    reference: Any
    group: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvalSet:
    name: str
    task: str
    samples: list[Sample]
    manifest_sha256: str = ""


def _field(item: dict, key: str, where: str):
    if key not in item:
        raise ValueError(f"{where}: missing '{key}'")
    return item[key]


def _validate(name: str, samples: list[Sample]) -> None:
    if not samples:
        raise ValueError(f"test set '{name}' has no samples")
    ids = [sample.id for sample in samples]
    if len(set(ids)) != len(ids):
        raise ValueError(f"test set '{name}' has duplicate sample ids")
    for sample in samples:
        if not sample.path.is_file():
            raise FileNotFoundError(f"sample '{sample.id}' file not found: {sample.path}")


def _extract_group(item: dict) -> str | None:
    if item.get("group"):
        return str(item["group"])
    parsed = parse_name(Path(str(item["file"])).name)
    return parsed.group if parsed else None


def load_evalset(name: str, root: Path | None = None) -> EvalSet:
    root = Path(root) if root else REPO_ROOT / load_config()["paths"]["testsets_dir"]
    folder = root / name
    manifest = folder / MANIFEST_NAME
    if not manifest.is_file():
        raise FileNotFoundError(f"no manifest for test set '{name}': {manifest}")
    raw_bytes = manifest.read_bytes()
    manifest_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8"))
    task = _field(data, "task", name)
    samples = []
    for item in _field(data, "samples", name):
        group = _extract_group(item)
        meta = {k: v for k, v in item.items() if k not in CORE_KEYS}
        if group and "group" not in meta:
            meta["group"] = group
        samples.append(
            Sample(
                id=_field(item, "id", name),
                path=folder / _field(item, "file", name),
                reference=_field(item, "reference", name),
                group=group,
                metadata=meta,
            )
        )
    _validate(name, samples)

    return EvalSet(name, task, samples, manifest_sha256=manifest_sha256)
