import argparse
import hashlib
from pathlib import Path

import numpy as np

from tools.audio_io import read_wav, write_wav
from tools.phase3_common import load_audio_config, read_rows, write_rows

ROW_FIELDS = ["id", "source_clip", "noise_source", "noise_corpus", "noise_file", "snr_db", "seed", "purpose"]


def seeded_rng(seed, *parts):
    digest = hashlib.sha256("|".join([str(seed), *map(str, parts)]).encode()).hexdigest()
    return np.random.default_rng(int(digest[:16], 16))


def rms(signal):
    return float(np.sqrt(np.mean(signal**2))) or 1.0


def mix(speech, noise, snr_db, rng):
    noise = np.tile(noise, -(-len(speech) // len(noise)))
    start = int(rng.integers(0, len(noise) - len(speech) + 1))
    noise = noise[start : start + len(speech)]
    mixed = speech + noise * rms(speech) / (rms(noise) * 10 ** (snr_db / 20))
    return mixed / max(1.0, float(np.abs(mixed).max()))


def usable_noise(cfg, purpose):
    rows = [r for r in read_rows(cfg["manifest"]) if r[f"allowed_{purpose}"] == "yes"]
    return [(r["corpus"], p) for r in rows for p in sorted(Path(r["local_dir"]).rglob("*.wav"))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("clips")
    parser.add_argument("--purpose", choices=["test", "train"], required=True)
    args = parser.parse_args()
    cfg = load_audio_config()["noise"]
    pool = usable_noise(cfg, args.purpose)
    if not pool:
        raise SystemExit("no noise files allowed for this purpose")
    out_dir, rows = Path(cfg["output_dir"]), []
    for clip in sorted(Path(args.clips).rglob("*.wav")):
        speech, info = read_wav(clip)
        for snr in cfg["snr_db"]:
            rng = seeded_rng(cfg["seed"], clip.name, snr)
            corpus, noise_path = pool[int(rng.integers(0, len(pool)))]
            noise, _ = read_wav(noise_path)
            name = f"{clip.stem}_snr{snr}.wav"
            out_dir.mkdir(parents=True, exist_ok=True)
            write_wav(out_dir / name, mix(speech, noise, snr, rng), info["rate"])
            rows.append(dict(zip(ROW_FIELDS, [name, clip.name, "mixed", corpus, noise_path.name, snr, cfg["seed"], args.purpose])))
    write_rows(out_dir / cfg["rows_file"], ROW_FIELDS, rows)
    print(f"{len(rows)} mixed clips in {out_dir}")


if __name__ == "__main__":
    main()
