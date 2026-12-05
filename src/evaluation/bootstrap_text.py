from collections.abc import Sequence
import random

import numpy as np

from .bootstrap_core import percentile_ci, resample_indices
from .metrics.scene import _token_f1
from .normalization import get_normalizer


def bootstrap_speech_or_ocr(
    refs: Sequence[str],
    hyps: Sequence[str],
    profile: str,
    groups: Sequence[str | None] | None,
    n_resamples: int,
    seed: int,
) -> tuple[dict[str, list[float]], bool]:
    import jiwer

    norm = get_normalizer(profile)
    n_refs = [norm(str(r)) for r in refs]
    n_hyps = [norm(str(h)) for h in hyps]
    w_stats = [jiwer.process_words(r, h) for r, h in zip(n_refs, n_hyps)]
    c_stats = [jiwer.process_characters(r, h) for r, h in zip(n_refs, n_hyps)]
    w_err = np.array([s.substitutions + s.deletions + s.insertions for s in w_stats], dtype=np.float64)
    w_len = np.array([s.hits + s.substitutions + s.deletions for s in w_stats], dtype=np.float64)
    c_err = np.array([s.substitutions + s.deletions + s.insertions for s in c_stats], dtype=np.float64)
    c_len = np.array([s.hits + s.substitutions + s.deletions for s in c_stats], dtype=np.float64)

    rng, wers, cers, grouped_used = random.Random(seed), [], [], False
    for _ in range(n_resamples):
        idx, g_used = resample_indices(len(refs), groups, rng)
        grouped_used = grouped_used or g_used
        wl, cl = float(w_len[idx].sum()), float(c_len[idx].sum())
        wers.append(float(w_err[idx].sum()) / wl if wl > 0 else 0.0)
        cers.append(float(c_err[idx].sum()) / cl if cl > 0 else 0.0)
    return {"wer": percentile_ci(wers), "cer": percentile_ci(cers)}, grouped_used


def bootstrap_keyword(
    refs: Sequence[str],
    hyps: Sequence[str],
    groups: Sequence[str | None] | None,
    n_resamples: int,
    seed: int,
) -> tuple[dict[str, list[float]], bool]:
    norm = get_normalizer()
    pos_m, hit_m, neg_m, fa_m = [], [], [], []
    for r, h in zip(refs, hyps):
        t, p = norm(str(r)), norm(str(h))
        if t:
            pos_m.append(1.0); hit_m.append(1.0 if t == p else 0.0); neg_m.append(0.0); fa_m.append(0.0)
        else:
            pos_m.append(0.0); hit_m.append(0.0); neg_m.append(1.0); fa_m.append(1.0 if p else 0.0)
    pos_a, hit_a, neg_a, fa_a = np.array(pos_m), np.array(hit_m), np.array(neg_m), np.array(fa_m)
    rng, recalls, fars, grouped_used = random.Random(seed), [], [], False
    for _ in range(n_resamples):
        idx, g_used = resample_indices(len(refs), groups, rng)
        grouped_used = grouped_used or g_used
        pt, nt = float(pos_a[idx].sum()), float(neg_a[idx].sum())
        recalls.append(float(hit_a[idx].sum()) / pt if pt > 0 else 1.0)
        fars.append(float(fa_a[idx].sum()) / nt if nt > 0 else 0.0)
    return {"recall": percentile_ci(recalls), "false_alarm_rate": percentile_ci(fars)}, grouped_used


def bootstrap_scene(
    refs: Sequence[str],
    hyps: Sequence[str],
    groups: Sequence[str | None] | None,
    n_resamples: int,
    seed: int,
) -> tuple[dict[str, list[float]], bool]:
    norm = get_normalizer()
    f1s, exacts = [], []
    for r, h in zip(refs, hyps):
        rn, hn = norm(str(r)), norm(str(h))
        f1s.append(_token_f1(rn, hn))
        exacts.append(1.0 if rn == hn else 0.0)
    f1_a, ex_a = np.array(f1s), np.array(exacts)
    rng, f1_b, ex_b, grouped_used = random.Random(seed), [], [], False
    for _ in range(n_resamples):
        idx, g_used = resample_indices(len(refs), groups, rng)
        grouped_used = grouped_used or g_used
        f1_b.append(float(f1_a[idx].mean()))
        ex_b.append(float(ex_a[idx].mean()))
    return {"token_f1": percentile_ci(f1_b), "exact_match": percentile_ci(ex_b)}, grouped_used
