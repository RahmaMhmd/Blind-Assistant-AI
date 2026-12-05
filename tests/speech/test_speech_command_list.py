import pytest

from src.service.speech.command_list import load_command_list
from src.service.speech.constants import UNKNOWN_INTENT
from tests.speech.support import SMOKE

LIST_PATH = SMOKE / "command_list_smoke.csv"
NAVIGATION = "INDOOR_NAVIGATION"
OUT_OF_SCOPE = ("READ_TRAFFIC_SIGN", "DETECT_EXPRESSION", "DETECT_COLOR")


def test_out_of_scope_intents_are_not_supported():
    commands = load_command_list(LIST_PATH)

    assert not any(commands.is_supported(name) for name in OUT_OF_SCOPE)


def test_labels_end_with_unknown():
    labels = load_command_list(LIST_PATH).labels

    assert labels[-1] == UNKNOWN_INTENT
    assert NAVIGATION in labels


def test_required_slot_is_read():
    commands = load_command_list(LIST_PATH)

    assert commands.required_slot(NAVIGATION) == "destination"
    assert commands.required_slot("REPEAT") is None


def test_unknown_in_the_file_is_ignored(tmp_path):
    path = tmp_path / "list.csv"
    path.write_text("intent\nREPEAT\nUNKNOWN\n", encoding="utf-8")

    assert load_command_list(path).labels == ["REPEAT", UNKNOWN_INTENT]


def test_missing_column_fails(tmp_path):
    path = tmp_path / "list.csv"
    path.write_text("name\nREPEAT\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_command_list(path)


def test_empty_list_fails(tmp_path):
    path = tmp_path / "list.csv"
    path.write_text("intent,supported\nREPEAT,false\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_command_list(path)
