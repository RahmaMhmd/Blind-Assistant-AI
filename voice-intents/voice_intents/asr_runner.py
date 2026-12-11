import hashlib
import time
import wave
from pathlib import Path
import numpy as np
import onnxruntime as ort
from .files import path, read_csv


def sha256_file(file_path):
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_pcm16(wav_path):
    with wave.open(str(wav_path), "rb") as handle:
        info = (handle.getframerate(), handle.getnchannels(), handle.getsampwidth())
        raw = handle.readframes(handle.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16)
    peak = int(np.max(np.abs(pcm.astype(np.int32)))) if len(pcm) else 0
    return pcm.astype(np.float32) / 32768.0, info, peak


def check_manifest_audio(manifest_rel, checks_cfg):
    mp = Path(manifest_rel) if Path(manifest_rel).is_absolute() else path(manifest_rel)
    rows = read_csv(mp) if Path(manifest_rel).is_absolute() else read_csv(manifest_rel)
    errors, expected_fmt = [], (checks_cfg["sample_rate"], checks_cfg["channels"], checks_cfg["sample_width"])
    for row in rows:
        wp = mp.parent / row["wav_file"]
        if not wp.exists():
            errors.append(f"missing {row['wav_file']}")
            continue
        samples, fmt, peak = read_pcm16(wp)
        if fmt != expected_fmt:
            errors.append(f"bad format {row['wav_file']} {fmt}")
        if len(samples) < checks_cfg["min_samples"]:
            errors.append(f"empty {row['wav_file']}")
        if peak >= checks_cfg["clip_peak"]:
            errors.append(f"clipped {row['wav_file']} peak={peak}")
    return rows, errors


class SileroVad:
    def __init__(self, model_path, vad_cfg):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.win, self.threshold, self.pad_ms = int(vad_cfg["window_samples"]), float(vad_cfg["threshold"]), int(vad_cfg["pad_ms"])

    def trim(self, samples, sample_rate):
        h = np.zeros((2, 1, 64), dtype=np.float32)
        c = np.zeros((2, 1, 64), dtype=np.float32)
        speech = []
        for start in range(0, len(samples), self.win):
            chunk = samples[start : start + self.win]
            if len(chunk) < self.win:
                chunk = np.pad(chunk, (0, self.win - len(chunk)))
            prob, h, c = self.sess.run(None, {"x": chunk[None, :], "h": h, "c": c})
            if float(prob[0, 0]) >= self.threshold:
                speech.append(start)
        if not speech:
            return samples[:0]
        pad = int(self.pad_ms * sample_rate / 1000)
        return samples[max(0, speech[0] - pad) : min(len(samples), speech[-1] + self.win + pad)]


class OmnilingualAsr:
    def __init__(self, model_cfg, asr_cfg):
        mdir = Path(model_cfg["dir"])
        self.model_path = mdir / model_cfg["model"]
        self.tokens = {int(p[1]): p[0] for line in (mdir / model_cfg["tokens"]).read_text(encoding="utf-8").splitlines()
                       if len(p := line.rsplit(" ", 1)) == 2}
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(asr_cfg["threads"])
        self.sess = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.sr, self.blank, self.eps = int(asr_cfg["sample_rate"]), int(asr_cfg["blank_id"]), float(asr_cfg["norm_eps"])

    def transcribe(self, samples):
        if len(samples) == 0:
            return "", 0.0, 0.0
        mean = float(np.mean(samples))
        normed = (samples - mean) / np.sqrt(max(float(np.mean((samples - mean) ** 2)), 0.0) + self.eps)
        t0 = time.perf_counter()
        ids = np.argmax(self.sess.run(None, {"x": normed[None, :].astype(np.float32)})[0][0], axis=-1)
        decode_s = time.perf_counter() - t0
        out, prev = [], -1
        for idx in ids:
            idx = int(idx)
            if idx != prev and idx != self.blank:
                out.append(self.tokens.get(idx, ""))
            prev = idx
        return "".join(out).strip(), round(decode_s * 1000.0, 1), round(decode_s / max(len(samples) / float(self.sr), 1e-6), 4)
