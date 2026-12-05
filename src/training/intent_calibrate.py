import math
from collections.abc import Sequence

import numpy as np

T_LOW = 0.05
T_HIGH = 10.0
GRID_POINTS = 200
ECE_BINS = 10
EPSILON = 1e-12


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    shifted = logits / temperature
    shifted = shifted - shifted.max(axis=1, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=1, keepdims=True)


def nll(logits: np.ndarray, targets: np.ndarray, temperature: float) -> float:
    probs = softmax(logits, temperature)
    return float(-np.log(probs[np.arange(len(targets)), targets] + EPSILON).mean())


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    """grid search in log space on dev data only"""
    grid = np.exp(np.linspace(math.log(T_LOW), math.log(T_HIGH), GRID_POINTS))
    return float(min(grid, key=lambda value: nll(logits, targets, value)))


def expected_calibration_error(confidence: Sequence[float], correct: Sequence[bool]) -> float:
    conf = np.asarray(confidence, dtype=float)
    hit = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, ECE_BINS + 1)
    total = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (conf > low) & (conf <= high)
        if inside.any():
            total += inside.mean() * abs(hit[inside].mean() - conf[inside].mean())
    return float(total)
