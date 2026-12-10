import shutil
import subprocess
import threading
import time
import wave
from pathlib import Path
import numpy as np


def _arecord_capture(sample_rate, channels, dtype, input_fn, warmup_s):
    cmd = ["arecord", "-q", "-t", "raw", "-f", "S16_LE", "-r", str(sample_rate), "-c", str(channels)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    chunks, lock = [], threading.Lock()

    def drain():
        while data := proc.stdout.read(4096):
            with lock:
                chunks.append(data)

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    try:
        if warmup_s > 0:
            time.sleep(warmup_s)
            with lock:
                chunks.clear()
        input_fn("Recording... press Enter to stop ")
    finally:
        proc.terminate()
        proc.wait()
        reader.join()
    raw = b"".join(chunks)
    width = np.dtype(dtype).itemsize
    return np.frombuffer(raw[: len(raw) - (len(raw) % width)], dtype=dtype)


def default_capture(sample_rate, channels, dtype, input_fn, warmup_s=0.0):
    try:
        import sounddevice as sd
    except (ImportError, OSError):
        if shutil.which("arecord"):
            return _arecord_capture(sample_rate, channels, dtype, input_fn, warmup_s)
        raise RuntimeError("sounddevice/PortAudio or arecord is required for microphone recording")
    chunks, lock = [], threading.Lock()

    def callback(indata, frames, time_info, status):
        with lock:
            chunks.append(indata.copy())

    with sd.InputStream(samplerate=sample_rate, channels=channels, dtype=dtype, callback=callback):
        if warmup_s > 0:
            time.sleep(warmup_s)
            with lock:
                chunks.clear()
        input_fn("Recording... press Enter to stop ")
    if not chunks:
        return np.zeros((0,), dtype=dtype)
    return np.concatenate(chunks, axis=0).reshape(-1)


def save_wav(target, samples, sample_rate, channels):
    wav_path = Path(target)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.asarray(samples, dtype=np.int16).reshape(-1)
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(pcm.dtype.itemsize)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def check_clip(samples, sample_rate, rec_cfg):
    pcm = np.asarray(samples, dtype=np.int32).reshape(-1)
    warnings = []
    duration = len(pcm) / float(sample_rate) if sample_rate > 0 else 0.0
    if duration < rec_cfg["min_duration_s"]:
        warnings.append(f"short clip {duration:.2f}s")
    if len(pcm) == 0:
        warnings.append("almost silent")
        return warnings
    rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2)))
    if rms < rec_cfg["silence_rms"]:
        warnings.append("almost silent")
    if int(np.max(np.abs(pcm))) >= rec_cfg["clip_peak"]:
        warnings.append("clipped")
    return warnings
