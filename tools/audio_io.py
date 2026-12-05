import wave

import numpy as np

SAMPLE_DTYPE = np.int16


def read_wav(path):
    with wave.open(str(path), "rb") as handle:
        info = {
            "rate": handle.getframerate(),
            "channels": handle.getnchannels(),
            "width": handle.getsampwidth(),
            "frames": handle.getnframes(),
        }
        raw = handle.readframes(info["frames"])
    if info["width"] != np.dtype(SAMPLE_DTYPE).itemsize:
        raise ValueError(f"{path}: unsupported sample width {info['width']}")
    scale = float(np.iinfo(SAMPLE_DTYPE).max)
    data = np.frombuffer(raw, dtype=SAMPLE_DTYPE).astype(np.float32) / scale
    return data.reshape(-1, info["channels"]).mean(axis=1), info


def write_wav(path, samples, rate):
    scale = float(np.iinfo(SAMPLE_DTYPE).max)
    pcm = (np.clip(samples, -1.0, 1.0) * scale).astype(SAMPLE_DTYPE)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(np.dtype(SAMPLE_DTYPE).itemsize)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())


def duration_seconds(path):
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / handle.getframerate()
