import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import wave


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_tar_bz2(spec: dict, root: Path) -> None:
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


def fetch_hf_ct2(spec: dict, root: Path) -> None:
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


def verify_hf_parquet_wav(spec: dict, root: Path) -> bool:
    out_dir = root / spec["output_dir"]
    with (root / spec["manifest_file"]).open(encoding="utf-8") as handle:
        files = [row["file"] for row in csv.DictReader(handle)]
    if not all((out_dir / name).is_file() for name in files):
        return False
    locks = json.loads((root / spec["lock_file"]).read_text(encoding="utf-8"))["entries"]
    return all((out_dir / name).is_file() and sha256_file(out_dir / name) == want for name, want in locks.items())


def fetch_hf_parquet_wav(spec: dict, root: Path) -> None:
    from huggingface_hub import hf_hub_download
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf

    parquet = Path(hf_hub_download(
        repo_id=spec["repo_id"], filename=spec["parquet_file"],
        repo_type="dataset", revision=spec["revision"],
    ))
    got = sha256_file(parquet)
    if got != spec["parquet_sha256"]:
        raise RuntimeError(f"{spec['name']}: parquet sha256 mismatch got={got} want={spec['parquet_sha256']}")
    table = pq.read_table(parquet, columns=["audio", "text"])
    texts, audios = table["text"].to_pylist(), table["audio"].to_pylist()
    out_dir = root / spec["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = 0
    with (root / spec["manifest_file"]).open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            while idx < len(texts) and texts[idx] != row["transcript"]:
                idx += 1
            if idx >= len(texts):
                raise RuntimeError(f"{spec['name']}: transcript missing for {row['file']}")
            arr, sr = sf.read(io.BytesIO(audios[idx]["bytes"]), dtype="float32")
            mono = arr.mean(axis=1) if arr.ndim > 1 else arr
            pcm = (np.clip(mono, -1.0, 1.0) * 32767).astype(np.int16)
            with wave.open(str(out_dir / row["file"]), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(sr)
                wav.writeframes(pcm.tobytes())
            idx += 1
