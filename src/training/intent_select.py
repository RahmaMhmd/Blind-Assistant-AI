from dataclasses import dataclass

from .intent_bootstrap import bootstrap_ci, intervals_overlap
from .intent_cv import Pooled
from .intent_metrics import false_accept_rate, macro_f1

FAR_CAP = 0.02


@dataclass(frozen=True)
class Candidate:
    name: str
    complexity: int
    macro_f1: float | None
    f1_ci: tuple[float, float] | None
    false_accept: float | None


def score(name: str, complexity: int, pooled: Pooled, labels: list[str]) -> Candidate:
    def f1(indices):
        return macro_f1([pooled.true[i] for i in indices], [pooled.pred[i] for i in indices], labels)

    return Candidate(
        name,
        complexity,
        macro_f1(pooled.true, pooled.pred, labels),
        bootstrap_ci(f1, pooled.groups),
        false_accept_rate(pooled.true, pooled.pred),
    )


def select(candidates: list[Candidate], far_cap: float = FAR_CAP) -> Candidate | None:
    """best macro F1 under the cap and the simpler model wins when intervals overlap"""
    eligible = [c for c in candidates if c.false_accept is not None and c.false_accept <= far_cap and c.macro_f1 is not None]
    if not eligible:
        return None
    best = max(eligible, key=lambda c: c.macro_f1)
    if best.f1_ci is None:
        return best
    close = [c for c in eligible if c.f1_ci and intervals_overlap(c.f1_ci, best.f1_ci)]
    return min(close, key=lambda c: (c.complexity, -c.macro_f1))
