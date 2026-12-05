"""Augmentation using tools/mix_noise.py for SNR mixing."""
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

from tools.mix_noise import mix as _mix_noise


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float,
               rng: np.random.Generator) -> np.ndarray:
    return _mix_noise(clean, noise, snr_db, rng).astype(np.float32)


def speed_perturb(x: np.ndarray, factor: float) -> np.ndarray:
    frac = Fraction(factor).limit_denominator(100)
    return resample_poly(x, frac.denominator, frac.numerator).astype(np.float32)


def random_shift(x: np.ndarray, max_samples: int, rng: np.random.Generator) -> np.ndarray:
    k = int(rng.integers(-max_samples, max_samples + 1))
    return np.roll(x, k) if k else x


def spec_augment(feat: np.ndarray, rng: np.random.Generator, time_masks: int = 2,
                 max_t: int = 12, freq_masks: int = 2, max_f: int = 5) -> np.ndarray:
    out = feat.copy()
    for _ in range(time_masks):
        w = int(rng.integers(0, max_t + 1))
        s = int(rng.integers(0, max(1, out.shape[0] - w)))
        out[s:s + w, :] = 0.0
    for _ in range(freq_masks):
        w = int(rng.integers(0, max_f + 1))
        s = int(rng.integers(0, max(1, out.shape[1] - w)))
        out[:, s:s + w] = 0.0
    return out
