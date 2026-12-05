from collections.abc import Sequence
import random

import numpy as np

from .bootstrap_core import percentile_ci, resample_indices
from .bootstrap_detection import bootstrap_detection
from .bootstrap_text import bootstrap_keyword, bootstrap_scene, bootstrap_speech_or_ocr
from .metrics.classification import _is_match
from .metrics.ocr import OCR_PROFILE

DEFAULT_RESAMPLES = 1000
DEFAULT_SEED = 42


def _bootstrap_classification(
    refs: Sequence[object],
    hyps: Sequence[object],
    groups: Sequence[str | None] | None,
    n_resamples: int,
    seed: int,
) -> tuple[dict[str, list[float]], dict[str, list[float]], bool]:
    hits = np.array([1.0 if _is_match(r, h) else 0.0 for r, h in zip(refs, hyps)], dtype=np.float64)
    ref_strs = [str(r).strip() for r in refs]
    classes = sorted(set(ref_strs))
    cls_masks = {c: np.array([1.0 if r == c else 0.0 for r in ref_strs], dtype=np.float64) for c in classes}

    rng, accs, grouped_used = random.Random(seed), [], False
    cls_recalls: dict[str, list[float]] = {c: [] for c in classes}
    for _ in range(n_resamples):
        idx, g_used = resample_indices(len(refs), groups, rng)
        grouped_used = grouped_used or g_used
        h_sub = hits[idx]
        accs.append(float(h_sub.mean()) if len(idx) else 0.0)
        for c in classes:
            m = cls_masks[c][idx]
            denom = float(m.sum())
            if denom > 0:
                cls_recalls[c].append(float((h_sub * m).sum()) / denom)
    class_cis = {c: percentile_ci(vals) for c, vals in cls_recalls.items() if vals}
    return {"accuracy": percentile_ci(accs)}, class_cis, grouped_used


def compute_bootstrap_ci(
    task: str,
    references: Sequence,
    hypotheses: Sequence,
    groups: Sequence[str | None] | None = None,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> tuple[dict[str, list[float]], dict[str, list[float]], str]:
    if not references or n_resamples <= 0:
        return {}, {}, "none"
    cls_ci: dict[str, list[float]] = {}
    if task == "speech_recognition":
        ci, grouped = bootstrap_speech_or_ocr(references, hypotheses, "default", groups, n_resamples, seed)
    elif task == "ocr":
        ci, grouped = bootstrap_speech_or_ocr(references, hypotheses, OCR_PROFILE, groups, n_resamples, seed)
    elif task in ("image_classification", "intent_classification"):
        ci, cls_ci, grouped = _bootstrap_classification(references, hypotheses, groups, n_resamples, seed)
    elif task == "keyword_spotting":
        ci, grouped = bootstrap_keyword(references, hypotheses, groups, n_resamples, seed)
    elif task == "scene_description":
        ci, grouped = bootstrap_scene(references, hypotheses, groups, n_resamples, seed)
    elif task == "object_detection":
        ci, grouped = bootstrap_detection(references, hypotheses, groups, n_resamples, seed)
    else:
        return {}, {}, "none"
    return ci, cls_ci, f"{'group' if grouped else 'item'}_bootstrap_{n_resamples}"
