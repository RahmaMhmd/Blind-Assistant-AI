from collections import defaultdict
from collections.abc import Sequence

ACCURACY = "accuracy"


def _is_match(reference: object, hypothesis: object) -> bool:
    ref = str(reference).strip().lower()
    hyp = str(hypothesis).strip().lower()
    if ref == hyp:
        return True
    # handle comma-separated synsets (e.g. 'tench, tinca tinca' matching 'tench')
    synonyms = [s.strip() for s in hyp.split(",") if s.strip()]
    return ref in synonyms


def per_class_recall(
    references: Sequence[object],
    hypotheses: Sequence[object],
) -> dict[str, float]:
    """Return recall for each distinct reference label."""
    totals: dict[str, int] = defaultdict(int)
    hits: dict[str, int] = defaultdict(int)
    for ref, hyp in zip(references, hypotheses):
        key = str(ref).strip()
        totals[key] += 1
        if _is_match(ref, hyp):
            hits[key] += 1
    return {
        label: round(hits[label] / totals[label], 4)
        for label in sorted(totals)
        if totals[label] > 0
    }


def classification_metrics(
    references: Sequence[object],
    hypotheses: Sequence[object],
) -> dict[str, float]:
    """Calculate accuracy between predictions and ground truth."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have the same length")
    if not references:
        return {ACCURACY: 0.0}

    matches = sum(
        1.0 for ref, hyp in zip(references, hypotheses) if _is_match(ref, hyp)
    )
    return {ACCURACY: round(matches / len(references), 4)}
