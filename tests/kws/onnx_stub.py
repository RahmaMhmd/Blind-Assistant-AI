"""Builds a tiny ONNX model (mean over time, then a linear layer) without the onnx package.
Test helper only. It is not a trained model."""
import struct

import numpy as np


def _v(n):
    out = b""
    while True:
        b = n & 0x7F
        n >>= 7
        out += bytes([b | (0x80 if n else 0)])
        if not n:
            return out


def _f(num, wire, payload):
    tag = _v((num << 3) | wire)
    return tag + (_v(len(payload)) + payload if wire == 2 else payload)


def _s(num, text):
    return _f(num, 2, text.encode())


def _i(num, val):
    return _f(num, 0, _v(val))


def _vi(name, dims):
    shape = b"".join(_f(1, 2, _i(1, d)) for d in dims)
    tensor = _i(1, 1) + _f(2, 2, shape)
    return _s(1, name) + _f(2, 2, _f(1, 2, tensor))


def build_linear_model(weights: np.ndarray, frames: int, mels: int) -> bytes:
    k = weights.shape[1]
    w = weights.astype("<f4")
    init = b"".join(_i(1, d) for d in w.shape) + _i(2, 1) + _s(8, "W") + _f(9, 2, w.tobytes())
    attr = _s(1, "axes") + _i(20, 7) + _i(8, 1) + _i(8, 2)
    attr2 = _s(1, "keepdims") + _i(20, 2) + _i(3, 0)
    n1 = _s(1, "features") + _s(2, "m") + _s(4, "ReduceMean") + _f(5, 2, attr) + _f(5, 2, attr2)
    n2 = _s(1, "m") + _s(1, "W") + _s(2, "logits") + _s(4, "MatMul")
    graph = (_f(1, 2, n1) + _f(1, 2, n2) + _s(2, "g") + _f(5, 2, init)
             + _f(11, 2, _vi("features", [1, 1, frames, mels])) + _f(12, 2, _vi("logits", [1, k])))
    return _i(1, 8) + _f(8, 2, _s(1, "") + _i(2, 13)) + _f(7, 2, graph)
