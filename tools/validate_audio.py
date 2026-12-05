import argparse
from collections import defaultdict
import itertools
from pathlib import Path

import numpy as np
import soundfile as sf

from tools.audio_check import (
    AudioCheckResult, CLIPPING_PEAK_THRESHOLD, EXPECTED_CHANNELS, EXPECTED_SAMPLE_RATE,
    MAX_CLIPPED_RATIO, MAX_DURATION_SEC, MIN_DURATION_SEC, MIN_RMS_SILENCE, validate_wav,
)
from tools.audio_io import read_wav
from tools.phase3_common import load_audio_config


def longest_silence(data, rate, cfg):
    frame = int(rate * cfg["frame_ms"] / 1000)
    count = len(data) // frame
    if not count:
        return 0.0
    rms = np.sqrt((data[: count * frame].reshape(count, frame) ** 2).mean(axis=1))
    runs = [len(list(g)) for quiet, g in itertools.groupby(rms < cfg["silence_rms"]) if quiet]
    return max(runs, default=0) * cfg["frame_ms"] / 1000


def file_problems(data, info, cfg):
    seconds = info["frames"] / info["rate"] if info["rate"] else 0.0
    problems = []
    if info["rate"] != cfg["sample_rate"]:
        problems.append(f"sample rate {info['rate']}")
    if info["channels"] != cfg["channels"]:
        problems.append(f"channels {info['channels']}")
    if not cfg["min_seconds"] <= seconds <= cfg["max_seconds"]:
        problems.append(f"duration {seconds:.2f}s")
    if data.size and (np.abs(data) >= cfg["clip_level"]).mean() > cfg["max_clipped_fraction"]:
        problems.append("clipping")
    if longest_silence(data, info["rate"], cfg) > cfg["max_silence_seconds"]:
        problems.append("long silence")
    return problems


def duplicate_pairs(clips, cfg):
    by_length = defaultdict(list)
    for name, data in clips.items():
        by_length[len(data)].append(name)
    pairs = []
    for names in by_length.values():
        for a, b in itertools.combinations(names, 2):
            norm = np.linalg.norm(clips[a]) * np.linalg.norm(clips[b])
            if norm and float(clips[a] @ clips[b]) / norm >= cfg["near_duplicate_corr"]:
                pairs.append((a, b))
    return pairs


def _load_clip(path: Path):
    try:
        return read_wav(path)
    except Exception:
        info_sf = sf.info(str(path))
        arr, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return arr.mean(axis=1), {"rate": sr, "channels": int(info_sf.channels), "width": 2, "frames": len(arr)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python tools/validate_audio.py")
    parser.add_argument("folder")
    target = Path(parser.parse_args(argv).folder)
    if not target.exists():
        print(f"missing path: {target}")
        return 1
    cfg = load_audio_config()["audio"]
    wavs = [target] if target.is_file() else sorted(target.rglob("*.wav"))
    clips, report = {}, []
    for path in wavs:
        res = validate_wav(
            path, expected_sr=cfg["sample_rate"], expected_channels=cfg["channels"],
            min_duration_s=cfg["min_seconds"], max_duration_s=cfg["max_seconds"],
            clip_peak=cfg["clip_level"], max_clip_ratio=cfg["max_clipped_fraction"], min_rms=cfg["silence_rms"],
        )
        data, info = _load_clip(path)
        clips[path.name] = data
        probs = list(res.issues)
        if longest_silence(data, info["rate"], cfg) > cfg["max_silence_seconds"]:
            probs.append("long silence")
        report += [f"{path.name}: {p}" for p in probs]
    report += [f"near-duplicate takes: {a} and {b}" for a, b in duplicate_pairs(clips, cfg)]
    print("\n".join(report) or f"OK, {len(clips)} files")
    return 1 if report else 0


if __name__ == "__main__":
    raise SystemExit(main())
