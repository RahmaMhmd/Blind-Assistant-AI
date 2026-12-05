import json

import pytest

from src.service.speech.constants import UNKNOWN_INTENT as U
from src.training.intent_final import run_final
from src.training.intent_lock import LockedSetReused, lock_hash
from src.training.intent_rows import SentenceRow

LABELS = ["A", U]
WRITERS = [f"w{n}" for n in range(4)]
EXPECTED_ERRORS_FILE = "errors.csv"


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    lock = tmp_path / "lock.json"
    lock.write_text("{}", encoding="utf-8")
    rows = [SentenceRow(f"{label} {w}", label, w, {}) for w in WRITERS for label in LABELS for _ in range(3)]
    return lock, rows, tmp_path


def run(setup, predict=lambda text: (text.split()[0], 0.9)):
    lock, rows, root = setup
    return run_final(predict, lambda text, intent: {}, rows, LABELS, "m1", "set1", lock, "quiet",
                     root / "reports", marker_dir=root / "marks")


def test_a_perfect_model_scores_one_and_files_are_written(setup):
    result = run(setup)
    folder = next((setup[2] / "reports").iterdir())

    assert result["metrics"]["accuracy"]["value"] == 1.0
    assert result["card"]["dataset_lock_sha256"] == lock_hash(setup[0])
    assert {"result.json", "report.md", EXPECTED_ERRORS_FILE} <= {p.name for p in folder.iterdir()}


def test_second_scoring_of_the_same_model_and_set_is_refused(setup):
    run(setup)

    with pytest.raises(LockedSetReused):
        run(setup)


def test_predictions_follow_the_shared_row_contract(setup):
    run(setup)
    row = json.loads((setup[2] / "predictions" / "m1_set1.jsonl").read_text(encoding="utf-8").splitlines()[0])

    assert set(row) == {"id", "pred", "confidence", "latency_ms", "condition"}
    assert set(row["pred"]) == {"intent", "entities"}
    assert row["latency_ms"] >= 0


def test_confident_wrong_answers_lead_the_error_list(setup):
    run(setup, predict=lambda text: (U, 0.9) if text.startswith("A") else (U, 0.1))
    lines = (next((setup[2] / "reports").iterdir()) / EXPECTED_ERRORS_FILE).read_text(encoding="utf-8").splitlines()

    assert len(lines) > 1 and lines[1].split(",")[2] == "A"


def test_fewer_than_three_writers_gives_no_numbers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    lock = tmp_path / "lock.json"
    lock.write_text("{}", encoding="utf-8")
    rows = [SentenceRow(f"{label} {w}", label, w, {}) for w in WRITERS[:2] for label in LABELS for _ in range(20)]
    result = run_final(lambda t: (t.split()[0], 0.9), lambda t, i: {}, rows, LABELS, "m2", "set2", lock,
                       "quiet", tmp_path / "reports", marker_dir=tmp_path / "marks")

    assert all(entry["value"] is None for entry in result["metrics"].values())


def test_small_classes_get_no_recall_even_with_enough_writers(setup):
    result = run(setup)

    assert result["metrics"]["recall_A"]["value"] is not None
    lock, rows, root = setup
    few = [r for r in rows if r.group != WRITERS[0]][:6]
    small = run_final(lambda t: (t.split()[0], 0.9), lambda t, i: {}, few, LABELS, "m3", "set3", lock,
                      "quiet", root / "r2", marker_dir=root / "marks")

    assert small["metrics"]["recall_A"]["value"] is None
