import csv
import json
from pathlib import Path

import pytest

from src.training.intent_lock import LockedSetReused
from src.training.intent_run import main
from tests.speech.support import SMOKE, smoke_cases

WRITER_COUNT = 4
MODEL = "rules-smoke"


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "sentences.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text", "intent", "written_by", "destination"])
        for n in range(WRITER_COUNT):
            for case in smoke_cases():
                writer.writerow([case["text"], case["intent"], f"w{n}", case["destination"]])
    lock = tmp_path / "lock.json"
    lock.write_text("{}", encoding="utf-8")
    return path, lock


def common():
    return ["--commands", str(SMOKE / "command_list_smoke.csv")]


def test_select_chooses_the_rule_baseline_when_it_is_the_only_candidate(files, capsys):
    code = main(["select", *common(), "--train", str(files[0]), "--rules", str(SMOKE / "intent_rules_smoke.csv")])

    assert code == 0 and capsys.readouterr().out.strip() == "rules"
    assert json.loads(open("phase3/b/selection.json", encoding="utf-8").read())["chosen"] == "rules"


def final_args(files):
    args = ["final", *common(), "--test", str(files[0]), "--lock", str(files[1]), "--model", MODEL,
            "--testset", "smoke", "--condition", "quiet", "--rules", str(SMOKE / "intent_rules_smoke.csv"),
            "--slots", str(SMOKE / "slot_rules_smoke.csv")]
    return args


def test_final_scores_through_the_served_service_and_includes_slots(files):
    main(final_args(files))
    folder = next(Path("reports").iterdir())
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))

    assert result["metrics"]["accuracy"]["value"] == 1.0
    assert result["metrics"]["slot_exact_match"]["value"] == 1.0


def test_final_cannot_be_run_twice_on_the_same_set(files):
    main(final_args(files))

    with pytest.raises(LockedSetReused):
        main(final_args(files))
