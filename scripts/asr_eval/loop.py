import time
from dataclasses import dataclass, field

MINUTE = 60.0
OK = "OK"
NOT_RUN = "NOT RUN"
PARTIAL = "PARTIAL"


@dataclass
class Outcome:
    status: str
    reason: str = ""
    rows: list[dict] = field(default_factory=list)


def _row(adapter, sample) -> dict:
    started = time.perf_counter()
    hypothesis = adapter.predict(sample.path)
    return {
        "id": sample.id, "reference": sample.reference, "hypothesis": hypothesis,
        "wall_s": time.perf_counter() - started, "model_s": getattr(adapter, "model_seconds", None),
    }


def transcribe_all(adapter, samples, time_box_minutes: float, estimate_clips: int) -> Outcome:
    """time a few clips first and refuse a run that cannot finish inside the box"""
    budget = time_box_minutes * MINUTE
    started = time.perf_counter()
    outcome = Outcome(OK)

    for index, sample in enumerate(samples):
        outcome.rows.append(_row(adapter, sample))
        elapsed = time.perf_counter() - started
        if index + 1 == estimate_clips:
            projected = elapsed / estimate_clips * len(samples)
            if projected > budget:
                return Outcome(NOT_RUN, f"projected {projected / MINUTE:.0f} min exceeds the {time_box_minutes:.0f} min box", outcome.rows)
        if elapsed > budget:
            return Outcome(PARTIAL, f"stopped after {index + 1} of {len(samples)} clips", outcome.rows)
    return outcome
