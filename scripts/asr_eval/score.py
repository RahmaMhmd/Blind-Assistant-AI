import jiwer

from src.training.intent_bootstrap import bootstrap_ci


def clip_counts(reference: str, hypothesis: str, normalize) -> dict:
    ref, hyp = normalize(reference), normalize(hypothesis)
    if not ref:
        raise ValueError("reference is empty after normalization")
    words = jiwer.process_words(ref, hyp)
    chars = jiwer.process_characters(ref, hyp)
    return {
        "w_err": words.substitutions + words.deletions + words.insertions,
        "w_len": words.substitutions + words.deletions + words.hits,
        "c_err": chars.substitutions + chars.deletions + chars.insertions,
        "c_len": chars.substitutions + chars.deletions + chars.hits,
    }


def rate(counts: list[dict], indices, err: str, length: str) -> float | None:
    """corpus level rate, not the mean of clip rates"""
    total = sum(counts[i][length] for i in indices)
    return sum(counts[i][err] for i in indices) / total if total else None


def score(counts: list[dict], groups: list[str]) -> dict:
    everything = range(len(counts))
    out = {}
    for name, err, length in (("wer", "w_err", "w_len"), ("cer", "c_err", "c_len")):
        out[name] = {
            "value": rate(counts, everything, err, length),
            "ci": bootstrap_ci(lambda idx: rate(counts, idx, err, length), groups),
        }
    return out


def paired_wer_difference(off: list[dict], on: list[dict], groups: list[str]) -> dict:
    """post processing on minus off over the same clips"""
    def diff(indices):
        first, second = rate(off, indices, "w_err", "w_len"), rate(on, indices, "w_err", "w_len")
        return None if first is None else second - first

    return {"value": diff(range(len(off))), "ci": bootstrap_ci(diff, groups)}
