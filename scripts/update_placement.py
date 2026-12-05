import argparse
import json
import re
import sys
from pathlib import Path

from src.placement.checks import entry_problems
from src.placement.models import FeatureEntry

from .artifact_hash import artifact_sha256

FEATURES_DIR = Path("placement/features")
MAX_VERSION = 32
TENTATIVE = "tentative"


def _block(text: str, role: str) -> tuple[int, int]:
    start = text.index(f'"{role}": {{')
    end = text.index("\n  }", start)
    return start, end


def update_text(text: str, role: str, sha: str, version: str, note: str) -> str:
    if not 0 < len(version) <= MAX_VERSION:
        raise ValueError("version must be 1 to 32 characters")
    start, end = _block(text, role)
    block = text[start:end]
    block = re.sub(r'"version": [^,\n]+', f'"version": {json.dumps(version)}', block, count=1)
    block = re.sub(r'"sha256": [^,\n]+', f'"sha256": "{sha}"', block, count=1)
    if note:
        block = re.sub(r'"notes": "(.*)"', lambda m: f'"notes": {json.dumps(m.group(1) + " " + note)}', block, count=1)
    return text[:start] + block + text[end:]


def apply(feature: str, role: str, artifact: Path, version: str, note: str, root: Path = Path(".")) -> Path:
    path = root / FEATURES_DIR / f"{feature}.json"
    text = path.read_text(encoding="utf-8")
    new_text = update_text(text, role, artifact_sha256(artifact), version, note)
    entry = FeatureEntry.model_validate(json.loads(new_text))
    problems = entry_problems(feature, entry)
    if entry.status.value != TENTATIVE or problems:
        raise ValueError(f"refused: {problems or 'status must stay tentative'}")
    path.write_text(new_text, encoding="utf-8")
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.update_placement")
    parser.add_argument("--feature", required=True)
    parser.add_argument("--role", choices=["primary", "fallback"], required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--note", default="")
    args = parser.parse_args(argv)
    print(apply(args.feature, args.role, args.artifact, args.version, args.note))
    return 0


if __name__ == "__main__":
    sys.exit(main())
