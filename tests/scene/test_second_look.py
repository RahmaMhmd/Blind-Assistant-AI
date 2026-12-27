import pytest

KNIFE = '[["knife",700,850]]'
TABLE = ["table", 500, 700]


def said(response) -> str:
    return response.json()["data"]["description"]


def test_a_danger_that_the_first_look_missed_is_heard_first(vllm, post_scene):
    vllm.reply("ok", things=[TABLE])
    vllm.dangers = KNIFE

    assert said(post_scene()) == "خلي بالك، على يمينك سكينة. ده مطبخ. قدامك ترابيزة."


def test_the_same_danger_is_not_said_twice(vllm, post_scene):
    vllm.reply("ok", hazards=[["knives", 800, 800]])
    vllm.dangers = KNIFE

    assert said(post_scene()) == "خلي بالك، على يمينك سكاكين. ده مطبخ."


def test_a_bad_photo_stays_a_bad_photo(vllm, post_scene):
    vllm.reply("dark")
    vllm.dangers = KNIFE

    assert "سكينة" not in said(post_scene())


@pytest.mark.parametrize("broken", ["cut [", "[[1]]", None, '[["",1,2]]'])
def test_a_broken_second_look_keeps_the_first_answer(vllm, post_scene, broken):
    vllm.reply("ok", things=[TABLE])
    vllm.dangers = broken

    assert said(post_scene()) == "ده مطبخ. قدامك ترابيزة."


def test_the_second_look_can_be_closed(vllm, post_scene):
    vllm.reply("ok")
    post_scene(second_look=False)

    assert vllm.second_request is None


def test_the_second_look_can_only_use_our_names(vllm, post_scene):
    vllm.reply("ok")
    post_scene()
    grammar = vllm.second_request["structured_outputs"]["grammar"]

    assert '"stairs"' in grammar and '"knife"' in grammar
    assert "{dangers}" not in vllm.second_request["messages"][0]["content"]
