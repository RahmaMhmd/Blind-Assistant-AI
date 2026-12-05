import math
from collections.abc import Sequence
from dataclasses import dataclass

from src.service.speech.constants import UNKNOWN_INTENT


@dataclass(frozen=True)
class CurvePoint:
    threshold: float
    coverage: float | None
    false_accept: float | None


def _accepted(pred: str, conf: float, threshold: float) -> bool:
    return pred != UNKNOWN_INTENT and conf >= threshold


def abstain_curve(true: Sequence[str], pred: Sequence[str], conf: Sequence[float]) -> list[CurvePoint]:
    """coverage is the accepted share of in scope items and false accept is the accepted share of out of scope"""
    inside = [(p, c) for t, p, c in zip(true, pred, conf) if t != UNKNOWN_INTENT]
    outside = [(p, c) for t, p, c in zip(true, pred, conf) if t == UNKNOWN_INTENT]
    ceiling = math.nextafter(max(conf, default=0.0), 2.0)
    points = []

    for threshold in sorted({*conf, ceiling}):
        covered = sum(_accepted(p, c, threshold) for p, c in inside)
        leaked = sum(_accepted(p, c, threshold) for p, c in outside)
        points.append(CurvePoint(
            threshold,
            covered / len(inside) if inside else None,
            leaked / len(outside) if outside else None,
        ))
    return points


def choose_threshold(curve: Sequence[CurvePoint], far_cap: float) -> CurvePoint | None:
    """lowest threshold that keeps false accept at or under the cap"""
    if any(point.false_accept is None for point in curve):
        return None
    return next((point for point in curve if point.false_accept <= far_cap), None)
