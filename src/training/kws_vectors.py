"""Writes the feature parity test vector for the mobile team. SMOKE data: a synthetic tone, not speech."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from src.training.kws_features import SR, WINDOW_SAMPLES, log_mel


def build(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    t = np.arange(WINDOW_SAMPLES) / SR
    x = (0.3 * np.hanning(WINDOW_SAMPLES) * (np.sin(2 * np.pi * 700 * t) + np.sin(2 * np.pi * 1500 * t)) / 2)
    pcm = (x * 32767).astype(np.int16)
    wavfile.write(out / "parity_smoke.wav", SR, pcm)
    feats = log_mel(pcm.astype(np.float32) / 32768.0)
    (out / "parity_smoke_logmel.f32").write_bytes(feats.astype("<f4").tobytes())
    info = {"label": "SMOKE synthetic tone, not speech, not for accuracy",
            "wav_sha256": hashlib.sha256((out / "parity_smoke.wav").read_bytes()).hexdigest(),
            "logmel_f32_sha256": hashlib.sha256((out / "parity_smoke_logmel.f32").read_bytes()).hexdigest(),
            "logmel_shape": list(feats.shape), "layout": "row-major [frames, mels], little endian float32",
            "tolerance_note": "TBD, set after the first phone implementation is compared"}
    (out / "manifest.json").write_text(json.dumps(info, indent=2))
    return info


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
