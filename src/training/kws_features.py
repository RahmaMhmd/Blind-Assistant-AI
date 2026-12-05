"""Log-mel features for the keyword spotter. Pure numpy so the phone can reproduce it."""
import numpy as np

SR = 16000
WIN = 400
HOP = 160
NFFT = 512
N_MELS = 40
FMIN = 20.0
FMAX = 7600.0
WINDOW_SAMPLES = 24000
N_FRAMES = 1 + (WINDOW_SAMPLES - WIN) // HOP


def _mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def _inv_mel(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank() -> np.ndarray:
    pts = _inv_mel(np.linspace(_mel(FMIN), _mel(FMAX), N_MELS + 2))
    bins = np.fft.rfftfreq(NFFT, 1.0 / SR)
    fb = np.zeros((N_MELS, bins.size))
    for i in range(N_MELS):
        lo, mid, hi = pts[i], pts[i + 1], pts[i + 2]
        up = (bins - lo) / (mid - lo)
        down = (hi - bins) / (hi - mid)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb.astype(np.float32)


_FB = mel_filterbank()
_HANN = np.hanning(WIN + 1)[:-1].astype(np.float32)


def fit_window(x: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Pad short clips with zeros (centered). Long clips: loudest window, or random if rng is given."""
    x = np.asarray(x, dtype=np.float32)
    n = x.size
    if n < WINDOW_SAMPLES:
        pad = WINDOW_SAMPLES - n
        left = pad // 2
        return np.pad(x, (left, pad - left))
    if n == WINDOW_SAMPLES:
        return x
    if rng is not None:
        start = int(rng.integers(0, n - WINDOW_SAMPLES + 1))
        return x[start:start + WINDOW_SAMPLES]
    energy = np.cumsum(np.concatenate([[0.0], x.astype(np.float64) ** 2]))
    sums = energy[WINDOW_SAMPLES:] - energy[:-WINDOW_SAMPLES]
    start = int(np.argmax(sums))
    return x[start:start + WINDOW_SAMPLES]


def log_mel(window: np.ndarray) -> np.ndarray:
    """(N_FRAMES, N_MELS) float32. Per-mel mean over time is subtracted (CMN)."""
    if window.size != WINDOW_SAMPLES:
        raise ValueError(f"window must have {WINDOW_SAMPLES} samples, got {window.size}")
    idx = np.arange(N_FRAMES)[:, None] * HOP + np.arange(WIN)[None, :]
    frames = window[idx] * _HANN
    power = np.abs(np.fft.rfft(frames, n=NFFT, axis=1)) ** 2
    mel = np.log(power @ _FB.T + 1e-6)
    return (mel - mel.mean(axis=0, keepdims=True)).astype(np.float32)
