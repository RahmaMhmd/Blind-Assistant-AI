from collections.abc import Sequence
import random

import numpy as np

from .bootstrap_core import percentile_ci, resample_indices


def precompute_image_matches(refs: Sequence[dict], hyps: Sequence[dict]):
    from src.quantization.metrics import iou_matrix
    from .metrics.detection import THRESHOLDS

    classes = sorted({int(lbl) for ref in refs for lbl in ref.get("labels", [])})
    npos_by_cls: dict[int, list[int]] = {c: [0] * len(refs) for c in classes}
    matches: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    for img_idx, (ref, hyp) in enumerate(zip(refs, hyps)):
        r_boxes, r_labels = ref.get("boxes", []), ref.get("labels", [])
        h_boxes, h_scores, h_labels = hyp.get("boxes", []), hyp.get("scores", []), hyp.get("labels", [])
        for c in classes:
            gt_list = [b for b, l in zip(r_boxes, r_labels) if int(l) == c]
            npos_by_cls[c][img_idx] = len(gt_list)
            pred_list = sorted(
                ((float(s), b) for b, s, l in zip(h_boxes, h_scores, h_labels) if int(l) == c),
                key=lambda item: item[0],
                reverse=True,
            )
            if not pred_list:
                continue
            scores_arr = np.array([p[0] for p in pred_list], dtype=np.float32)
            tp_mat = np.zeros((len(THRESHOLDS), len(pred_list)), dtype=np.float32)
            if gt_list:
                gt_arr = np.asarray(gt_list, dtype=np.float32).reshape(-1, 4)
                p_arr = np.asarray([p[1] for p in pred_list], dtype=np.float32).reshape(-1, 4)
                ious = iou_matrix(p_arr, gt_arr)
                best_gt = np.argmax(ious, axis=1)
                best_iou = ious[np.arange(len(pred_list)), best_gt]
                for t_idx, thr in enumerate(THRESHOLDS):
                    used: set[int] = set()
                    for p_idx in range(len(pred_list)):
                        g_idx = int(best_gt[p_idx])
                        if best_iou[p_idx] >= thr and g_idx not in used:
                            tp_mat[t_idx, p_idx] = 1.0
                            used.add(g_idx)
            matches[(c, img_idx)] = (scores_arr, tp_mat)
    return classes, npos_by_cls, matches


def bootstrap_detection(
    refs: Sequence[dict],
    hyps: Sequence[dict],
    groups: Sequence[str | None] | None,
    n_resamples: int,
    seed: int,
) -> tuple[dict[str, list[float]], bool]:
    from .metrics.detection import THRESHOLDS, _ap_for_curve

    classes, npos_by_cls, matches = precompute_image_matches(refs, hyps)
    if not classes:
        return {"map50": [0.0, 0.0], "map50_95": [0.0, 0.0]}, False

    rng, map50s, map95s, grouped_used, n_thr = random.Random(seed), [], [], False, len(THRESHOLDS)
    for _ in range(n_resamples):
        idx, g_used = resample_indices(len(refs), groups, rng)
        grouped_used = grouped_used or g_used
        aps_thr = [[] for _ in range(n_thr)]
        for c in classes:
            npos = sum(npos_by_cls[c][i] for i in idx)
            if npos == 0:
                continue
            parts = [matches[(c, i)] for i in idx if (c, i) in matches]
            if not parts:
                for t in range(n_thr):
                    aps_thr[t].append(0.0)
                continue
            sc = np.concatenate([p[0] for p in parts])
            tp_sorted = np.concatenate([p[1] for p in parts], axis=1)[:, np.argsort(-sc, kind="mergesort")]
            for t in range(n_thr):
                tp_cum = np.cumsum(tp_sorted[t])
                fp_cum = np.cumsum(1.0 - tp_sorted[t])
                aps_thr[t].append(_ap_for_curve(tp_cum / npos, tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)))
        thr_means = [float(np.mean(a)) if a else 0.0 for a in aps_thr]
        map50s.append(round(thr_means[0], 4))
        map95s.append(round(float(np.mean(thr_means)), 4))
    return {"map50": percentile_ci(map50s), "map50_95": percentile_ci(map95s)}, grouped_used
