import json

import numpy as np

from src.service.speech.constants import UNKNOWN_INTENT as U
from src.service.speech.serving_card import CARD_FILE, load_card
from src.training.intent_package import REPORT_FILE, calibrate_and_write
from src.training.intent_rows import SentenceRow

LABELS = ["A", "B", U]
SEED = 3
PER_CLASS = 40


def dev_rows():
    return [SentenceRow(f"{label} {n}", label, f"w{n % 4}", {}) for label in LABELS for n in range(PER_CLASS)]


def noisy_logits(text):
    rng = np.random.default_rng(SEED + len(text) + ord(text[0]))
    row = rng.normal(0, 1, len(LABELS))
    row[LABELS.index(text.split()[0])] += 3
    return row.tolist()


def test_card_is_written_and_loadable_by_the_service(tmp_path):
    report = calibrate_and_write(noisy_logits, LABELS, dev_rows(), tmp_path, "model-a", "v1", far_cap=0.2)
    card = load_card(tmp_path)

    assert report["threshold_found"] and card.calibrated
    assert card.temperature == report["temperature"] and 0 < card.abstain_threshold <= 1.0


def test_calibration_report_is_saved_next_to_the_card(tmp_path):
    calibrate_and_write(noisy_logits, LABELS, dev_rows(), tmp_path, "model-a", "v1", far_cap=0.2)

    assert "ece_dev" in json.loads((tmp_path / REPORT_FILE).read_text(encoding="utf-8"))


def test_without_out_of_scope_dev_rows_no_card_is_written(tmp_path):
    rows = [r for r in dev_rows() if r.intent != U]
    report = calibrate_and_write(noisy_logits, LABELS, rows, tmp_path, "model-a", "v1")

    assert report["threshold_found"] is False
    assert not (tmp_path / CARD_FILE).exists()
