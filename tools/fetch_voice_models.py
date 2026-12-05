import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

import yaml

DEFAULT_CONFIG = Path("configs/model_downloads.yaml")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_sha256(placement: dict, spec: dict) -> str:
    sha = placement["features"][spec["placement_feature"]][spec["placement_role"]].get("sha256")
    if not sha:
        raise ValueError(f"missing sha256 in placement for {spec['placement_feature']}.{spec['placement_role']}")
    return sha


def _fetch_tar_bz2(spec: dict, root: Path) -> None:
    out_dir = root / spec["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "model.tar.bz2"
        urllib.request.urlretrieve(spec["url"], archive)
        wanted = {f"{spec['archive_prefix'].rstrip('/')}/{n}": n for n in spec["extract_files"]}
        with tarfile.open(archive, "r:bz2") as tar:
            for member in tar.getmembers():
                src = tar.extractfile(member) if member.name in wanted else None
                if src is not None:
                    with (out_dir / wanted[member.name]).open("wb") as dst:
                        shutil.copyfileobj(src, dst)


def _fetch_hf_ct2(spec: dict, root: Path) -> None:
    from huggingface_hub import snapshot_download

    out_dir = root / spec["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    snap = snapshot_download(repo_id=spec["repo_id"], revision=spec["revision"])
    converter = shutil.which("ct2-transformers-converter") or str(Path(sys.executable).with_name("ct2-transformers-converter"))
    subprocess.check_call([
        converter, "--model", snap, "--output_dir", str(out_dir),
        "--quantization", spec["quantization"], "--copy_files", *spec["copy_files"], "--force",
    ])
    card = {"name": spec["name"], "version": spec["card_version"]}
    (out_dir / "serving_card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")


def fetch_models(config_path: Path, root: Path, only: str | None = None, verify_only: bool = False) -> list[str]:
    cfg = yaml.safe_load((root / config_path).read_text(encoding="utf-8"))
    placement = json.loads((root / cfg["placement_file"]).read_text(encoding="utf-8"))
    verified: list[str] = []
    for name, raw_spec in cfg["models"].items():
        if only and name != only:
            continue
        spec = {**raw_spec, "name": name}
        want = expected_sha256(placement, spec)
        artifact = root / spec["output_dir"] / spec["artifact_file"]
        if artifact.is_file() and sha256_file(artifact) == want:
            verified.append(f"{name}: ok")
            continue
        if verify_only:
            raise RuntimeError(f"{name}: missing or sha256 mismatch at {artifact}")
        (_fetch_tar_bz2 if spec["kind"] == "tar_bz2" else _fetch_hf_ct2)(spec, root)
        got = sha256_file(artifact)
        if got != want:
            raise RuntimeError(f"{name}: sha256 mismatch got={got} want={want}")
        verified.append(f"{name}: downloaded")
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
