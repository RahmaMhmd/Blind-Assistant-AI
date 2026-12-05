import json

import pytest

from src.service.speech.serving_card import CARD_FILE, MAX_VERSION_CHARS, load_card


def write(tmp_path, **card):
    (tmp_path / CARD_FILE).write_text(json.dumps(card), encoding="utf-8")
    return tmp_path


def test_card_loads(tmp_path):
    card = load_card(write(tmp_path, name="model-a", version="1.0"))

    assert (card.name, card.version, card.calibrated) == ("model-a", "1.0", False)


def test_bad_name_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        load_card(write(tmp_path, name="Bad Name", version="1"))


def test_long_version_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        load_card(write(tmp_path, name="model-a", version="v" * (MAX_VERSION_CHARS + 1)))


def test_unknown_field_is_rejected(tmp_path):
    with pytest.raises(TypeError):
        load_card(write(tmp_path, name="model-a", version="1", extra=1))
