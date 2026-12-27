import hashlib
from pathlib import Path

HASH_SUFFIX = ".sha256"


def load_prompt(path: Path) -> str:
    """a prompt changed without its hash stops the service at start"""
    raw = path.read_bytes()
    expected = path.with_suffix(HASH_SUFFIX).read_text(encoding="utf-8").split()[0]

    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"{path.name} does not match its sha256 file")

    return raw.decode("utf-8")
