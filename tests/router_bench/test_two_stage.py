import json
from pathlib import Path
from types import SimpleNamespace

from router_bench.settings import load_features, load_settings
from router_bench.two_stage import decide, route_schema

CFG = load_settings()
FEATURES = load_features(CFG)


def caller(*replies):
    queue, seen = list(replies), []

    def call(system, rules, with_image):
        seen.append(rules)
        return json.dumps(queue.pop(0)), 10.0, 3
    return call, seen


def test_route_schema_has_no_answer():
    moves = route_schema(CFG, list(FEATURES))["properties"]["action"]["enum"]
    assert "currency" in moves and "answer" not in moves


def test_feature_is_final_after_one_call():
    call, seen = caller({"action": "currency"})
    _, ms, _, reply = decide(SimpleNamespace(image=Path("x.jpg")), CFG, FEATURES, call)
    assert reply["action"] == "run_feature" and reply["feature"] == "currency" and len(seen) == 1


def test_photo_question_without_photo_is_no_image():
    call, seen = caller({"action": "photo_question"})
    reply = decide(SimpleNamespace(image=None), CFG, FEATURES, call)[3]
    assert reply["action"] == "unknown" and reply["reason"] == "no_image" and len(seen) == 1


def test_photo_question_gets_answer_in_second_call():
    call, seen = caller({"action": "photo_question"}, {"action": "answer", "text": "ده أسود"})
    _, ms, tokens, reply = decide(SimpleNamespace(image=Path("x.jpg")), CFG, FEATURES, call)
    assert reply["action"] == "answer" and ms == 20.0 and tokens == 6 and len(seen) == 2


def test_not_supported_and_not_sure_reasons():
    call, _ = caller({"action": "not_supported"})
    assert decide(SimpleNamespace(image=None), CFG, FEATURES, call)[3]["reason"] == "not_supported"
    call, _ = caller({"action": "photo_question"}, {"action": "unknown"})
    assert decide(SimpleNamespace(image=Path("x.jpg")), CFG, FEATURES, call)[3]["reason"] == "not_sure"
