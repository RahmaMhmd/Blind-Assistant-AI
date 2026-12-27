import json
import re

import pytest

from src.service.scene.reply import SceneReply
from src.service.scene.settings import SceneSettings
from src.service.scene.speech import FRONT, LEFT, RIGHT, SceneSpeech, side_of
from src.service.scene.words import SceneWords

WORDS = SceneWords(SceneSettings().words_path)
SPEECH = SceneSpeech(WORDS)


def reply(**fields) -> SceneReply:
    empty = {"status": "ok", "place": "street", "hazards": [], "things": []}

    return SceneReply.model_validate_json(json.dumps({**empty, **fields}))


def said(**fields) -> str:
    return SPEECH.say(reply(**fields))


@pytest.mark.parametrize(
    ("x", "side"), [(0, LEFT), (300, LEFT), (500, FRONT), (640, RIGHT), (1000, RIGHT)]
)
def test_the_side_comes_from_the_number(x, side):
    assert side_of(x) == side


def test_the_hazard_is_heard_first_and_only_once():
    words = said(
        place="kitchen",
        hazards=[["knives", 840, 350]],
        things=[["knives", 840, 350], ["stove", 480, 700], ["countertop", 100, 680]],
    )

    assert words == "خلي بالك، على يمينك سكاكين. ده مطبخ. قدامك بوتاجاز، وعلى شمالك رخامة."


def test_a_near_danger_is_a_warning_even_when_the_model_missed_it():
    assert said(things=[["dog", 330, 770]]) == "خلي بالك، على شمالك كلب. ده شارع."
    assert said(things=[["motorcycle", 360, 480]]) == "خلي بالك، قدامك موتوسيكل. ده شارع."
    assert said(things=[["car", 580, 400]]) == "ده شارع. قدامك عربية."


def test_stairs_at_the_feet_are_always_in_front():
    assert said(hazards=[["stair", 1000, 930]]) == "خلي بالك، قدامك سلم. ده شارع."
    assert said(hazards=[["stairs", 900, 500]]) == "خلي بالك، على يمينك سلم. ده شارع."


def test_the_same_thing_on_another_side_is_still_said():
    things = [["motorcycle", 360, 500], ["motorcycle", 100, 150], ["motorcycle", 400, 100]]

    assert said(things=things) == "خلي بالك، قدامك موتوسيكل. ده شارع. على شمالك موتوسيكل."


def test_an_unknown_hazard_is_never_silent():
    assert said(hazards=[["strange thing", 500, 900]]) == (
        "خلي بالك، قدامك حاجة مش عارفها. ده شارع."
    )


@pytest.mark.parametrize("empty", ["", " ", ">= 1000"])
def test_a_thing_without_a_name_does_not_lose_the_answer(empty):
    found = {"hazards": [["stairs", 500, 900], [empty, 1000, 1000]], "things": [[empty, 1, 2]]}

    assert said(**found) == "خلي بالك، قدامك سلم. ده شارع."


def test_an_unknown_thing_is_left_out():
    found = reply(things=[["paper towel roll", 400, 500], ["tree", 900, 500]])

    assert SPEECH.say(found) == "ده شارع. على يمينك شجرة."
    assert SPEECH.names(found) == ["شجرة"]


@pytest.mark.parametrize(
    ("name", "ours"),
    [
        ("Car", "car"),
        ("cars", "car"),
        ("lamp post", "pole"),
        ("hotel sign", "sign"),
        ("flower bed", "flowers"),
        ("water glass", "glass"),
        ("puppy", "dog"),
        ("owl candle holder", "candle"),
        ("plate with cake", "cake"),
        ("fire hydrant", "fire hydrant"),
        ("toy car", "toy"),
        ("unicorn", None),
    ],
)
def test_names_reach_our_word_list(name, ours):
    assert WORDS.known(name) == ours


def test_the_place_is_not_said_after_the_same_warning():
    assert said(place="stairway", hazards=[["stairs", 500, 800]]) == "خلي بالك، قدامك سلم."


def test_no_hazard_says_nothing_about_it():
    assert said() == "ده شارع."
    assert said(place="living room") == "دي صالة."


@pytest.mark.parametrize("status", ["dark", "blurry", "cut"])
def test_a_bad_photo_only_asks_for_a_new_one(status):
    words = said(status=status, hazards=[["stairs", 100, 900]])

    assert "تاني" in words
    assert "سلم" not in words


def test_the_word_file_is_complete():
    raw = json.loads(SceneSettings().words_path.read_text("utf-8"))
    things = raw["things"]

    assert set(raw["aliases"].values()) <= set(things)
    assert set(raw["danger"]) | set(raw["underfoot"]) <= set(things)
    assert set(raw["inside"]) <= set(things)
    assert not any(re.search("[A-Za-z]", word) for word in things.values())
    assert not any(re.search("[A-Za-z]", word) for word in raw["places"].values())
