import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from src.service.speech.serving_card import CARD_FILE

from .intent_abstain import abstain_curve, choose_threshold
from .intent_calibrate import expected_calibration_error, fit_temperature, softmax
from .intent_rows import SentenceRow
from .intent_select import FAR_CAP

REPORT_FILE = "calibration_dev.json"


def calibrate_and_write(
    logits_fn: Callable[[str], Sequence[float]],
    labels: list[str],
    dev_rows: Sequence[SentenceRow],
    out_dir: Path,
    name: str,
    version: str,
    far_cap: float = FAR_CAP,
) -> dict:
    """temperature and abstain threshold come from dev rows only"""
    logits = np.array([logits_fn(r.text) for r in dev_rows])
    targets = np.array([labels.index(r.intent) for r in dev_rows])
    temperature = fit_temperature(logits, targets)
    probs = softmax(logits, temperature)
    pred = [labels[i] for i in probs.argmax(axis=1)]
    conf = probs.max(axis=1).tolist()
    true = [r.intent for r in dev_rows]
    curve = abstain_curve(true, pred, conf)
    point = choose_threshold(curve, far_cap)

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "temperature": temperature,
        "ece_dev": expected_calibration_error(conf, [t == p for t, p in zip(true, pred)]),
        "threshold_found": point is not None,
        "curve": [[c.threshold, c.coverage, c.false_accept] for c in curve],
    }
    (out_dir / REPORT_FILE).write_text(json.dumps(report), encoding="utf-8")
    if point is not None:
        card = {"name": name, "version": version, "calibrated": True,
                "temperature": temperature, "abstain_threshold": point.threshold}
        (out_dir / CARD_FILE).write_text(json.dumps(card), encoding="utf-8")
    return report
