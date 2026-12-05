import json
import time

import pytest

from scripts.asr_eval.__main__ import NOT_RUN_EXIT, main
from tests.speech.support import encode, tone

TESTSET = "fake_set"
MODEL = "fake-model"
CLIPS = {"c1": ("one two three", "w1"), "c2": ("four five", "w1"), "c3": ("six seven eight", "w2"), "c4": ("nine ten", "w2")}
WRONG_FIRST = "one x three"


class FakeAdapter:
    name, task, device = MODEL, "speech_recognition", "cpu"

    def __init__(self, delay=0.0):
        self.delay = delay
        self.model_seconds = 0.0

    def predict(self, path):
        time.sleep(self.delay)
        self.model_seconds = 0.001
        reference = next(ref for key, (ref, _) in CLIPS.items() if key == path.stem)
        return WRONG_FIRST if path.stem == "c1" else reference


@pytest.fixture
def root(tmp_path):
    folder = tmp_path / "sets" / TESTSET
    folder.mkdir(parents=True)
    samples = []
    for key, (text, speaker) in CLIPS.items():
        (folder / f"{key}.wav").write_bytes(encode(tone(1)))
        samples.append({"id": key, "file": f"{key}.wav", "reference": text, "speaker": speaker})
    manifest = {"task": "speech_recognition", "samples": samples}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path / "sets"


def run(root, tmp_path, monkeypatch, adapter, *extra):
    monkeypatch.chdir(tmp_path)
    args = ["--model", MODEL, "--testset", TESTSET, "--out", "reports", "--estimate-clips", "2", *extra]
    return main(args, build=lambda name: adapter, root=root)


def test_completed_run_writes_the_standard_files(root, tmp_path, monkeypatch):
    assert run(root, tmp_path, monkeypatch, FakeAdapter()) == 0
    folder = next((tmp_path / "reports").iterdir())
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))

    assert result["metrics"]["wer"]["value"] == pytest.approx(1 / 10)
    assert result["card"]["groups"] == 2
    assert {"result.json", "report.md", "errors.csv"} <= {p.name for p in folder.iterdir()}
    assert (tmp_path / "predictions" / f"{MODEL}_{TESTSET}.jsonl").is_file()


def test_report_shows_claimed_next_to_measured(root, tmp_path, monkeypatch):
    run(root, tmp_path, monkeypatch, FakeAdapter())
    report = (next((tmp_path / "reports").iterdir()) / "report.md").read_text(encoding="utf-8")

    assert "| claimed |" in report and "p95" in report


def test_unfinishable_run_writes_not_run_and_no_numbers(root, tmp_path, monkeypatch):
    code = run(root, tmp_path, monkeypatch, FakeAdapter(delay=0.05), "--time-box-minutes", "0.0001")
    folder = next((tmp_path / "reports").iterdir())

    assert code == NOT_RUN_EXIT
    assert (folder / "report.md").read_text(encoding="utf-8").startswith("NOT RUN")
    assert not (folder / "result.json").exists()


def test_lexicon_switch_adds_a_paired_difference(root, tmp_path, monkeypatch):
    lexicon = tmp_path / "lex.csv"
    lexicon.write_text("variant,canonical\nx,two\n", encoding="utf-8")
    run(root, tmp_path, monkeypatch, FakeAdapter(), "--lexicon", str(lexicon))
    metrics = json.loads((next((tmp_path / "reports").iterdir()) / "result.json").read_text(encoding="utf-8"))["metrics"]

    assert metrics["wer_postprocess_on"]["value"] == pytest.approx(0.0)
    assert metrics["wer_postprocess_delta"]["value"] == pytest.approx(-1 / 10)
