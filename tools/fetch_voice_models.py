import argparse
import json
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.fetch_voice_helpers import (
    fetch_hf_ct2,
    fetch_hf_parquet_wav,
    fetch_tar_bz2,
    sha256_file,
    verify_hf_parquet_wav,
)

DEFAULT_CONFIG = Path("configs/model_downloads.yaml")


def expected_sha256(placement: dict, spec: dict) -> str:
    sha = placement["features"][spec["placement_feature"]][spec["placement_role"]].get("sha256")
    if not sha:
        raise ValueError(f"missing sha256 in placement for {spec['placement_feature']}.{spec['placement_role']}")
    return sha


def _fetch_one_model(name: str, spec: dict, placement: dict, root: Path, verify_only: bool) -> str:
    want = expected_sha256(placement, spec)
    artifact = root / spec["output_dir"] / spec["artifact_file"]
    if artifact.is_file() and sha256_file(artifact) == want:
        return f"{name}: ok"
    if verify_only:
        raise RuntimeError(f"{name}: missing or sha256 mismatch at {artifact}")
    (fetch_tar_bz2 if spec["kind"] == "tar_bz2" else fetch_hf_ct2)(spec, root)
    got = sha256_file(artifact)
    if got != want:
        raise RuntimeError(f"{name}: sha256 mismatch got={got} want={want}")
    return f"{name}: downloaded"


def _fetch_one_dataset(name: str, spec: dict, root: Path, verify_only: bool) -> str:
    if verify_hf_parquet_wav(spec, root):
        return f"{name}: ok"
    if verify_only:
        raise RuntimeError(f"{name}: missing files or sha256 mismatch in {root / spec['output_dir']}")
    fetch_hf_parquet_wav(spec, root)
    if not verify_hf_parquet_wav(spec, root):
        raise RuntimeError(f"{name}: sha256 verification failed after download")
    return f"{name}: downloaded"


def fetch_models(config_path: Path, root: Path, only: str | None = None, verify_only: bool = False) -> list[str]:
    cfg = yaml.safe_load((root / config_path).read_text(encoding="utf-8"))
    placement = json.loads((root / cfg["placement_file"]).read_text(encoding="utf-8"))
    verified: list[str] = []
    for name, raw_spec in cfg.get("models", {}).items():
        if not only or name == only:
            verified.append(_fetch_one_model(name, {**raw_spec, "name": name}, placement, root, verify_only))
    for name, raw_spec in cfg.get("datasets", {}).items():
        if not only or name == only:
            verified.append(_fetch_one_dataset(name, {**raw_spec, "name": name}, root, verify_only))
    return verified


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python tools/fetch_voice_models.py")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--model", default=None)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    for line in fetch_models(Path(args.config), Path("."), only=args.model, verify_only=args.verify_only):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
