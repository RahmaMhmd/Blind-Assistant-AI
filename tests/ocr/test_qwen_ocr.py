import json

import pytest

from src.contracts import ErrorCode, ErrorResponse
from tests.ocr.conftest import reply

MODEL = "ocr-qwen3.5-9b"
PAGE = [
    ("heading", "طريقة الاستخدام"),
    ("paragraph", "قرص كل 12 ساعة\nبعد الأكل"),
    ("heading", "Warning"),
    ("paragraph", "Keep away from children"),
]


def assert_error(response, code: ErrorCode, status: int):
    body = response.json()

    assert response.status_code == status
    assert set(body) == set(ErrorResponse.model_fields)
    assert (body["success"], body["errorCode"], body["modelName"]) == (False, code.value, MODEL)


def test_ok_keeps_the_reading_order_and_the_kinds(vllm, post_ocr):
    vllm.content = reply(*PAGE)
    body = post_ocr().json()

    assert body["success"] is True
    assert (body["modelName"], body["modelVersion"]) == (MODEL, "fp8")
    assert [(b["blockType"], b["text"]) for b in body["data"]["blocks"]] == PAGE
    assert body["data"]["extractedText"] == "\n".join(text for _, text in PAGE)


@pytest.mark.parametrize("content", [reply(), reply(("paragraph", "  "))])
def test_photo_without_text_is_no_text(vllm, post_ocr, content):
    vllm.content = content

    assert_error(post_ocr(), ErrorCode.NO_TEXT_DETECTED, 422)


@pytest.mark.parametrize(
    "content",
    [
        '{"text": "cut',
        "plain words",
        None,
        '{"text": "x"}',
        '{"text": "x", "blocks": []}',
        '{"text": "", "blocks": [{"blockType": "paragraph", "text": "x"}]}',
        '{"text": "x", "blocks": [{"blockType": "table", "text": "x"}]}',
        '{"text": "x", "blocks": [{"blockType": "paragraph", "text": "x"}], "more": 1}',
    ],
)
def test_broken_json_is_an_error(vllm, post_ocr, content):
    vllm.content = content

    assert_error(post_ocr(), ErrorCode.INTERNAL_SERVER_ERROR, 500)


def test_slow_server_times_out(vllm, post_ocr):
    vllm.content, vllm.delay = reply(*PAGE), 0.6

    assert_error(post_ocr(timeout_seconds=0.2), ErrorCode.REQUEST_TIMEOUT, 504)


def test_server_down_is_unavailable(vllm, post_ocr):
    vllm.close()

    assert_error(post_ocr(), ErrorCode.SERVICE_UNAVAILABLE, 503)


def test_server_error_is_unavailable(vllm, post_ocr):
    vllm.status = 500

    assert_error(post_ocr(), ErrorCode.SERVICE_UNAVAILABLE, 503)


def test_name_follows_the_model_that_answers(vllm, post_ocr):
    vllm.content = reply(*PAGE)

    assert post_ocr(vlm_model="team/Other-OCR").json()["modelName"] == "ocr-other-ocr"


def test_answer_from_another_model_is_refused(vllm, post_ocr):
    vllm.content, vllm.model = reply(*PAGE), "team/other"

    assert_error(post_ocr(), ErrorCode.INTERNAL_SERVER_ERROR, 500)


def test_different_words_are_logged_without_the_text(vllm, post_ocr, caplog):
    vllm.content = reply(*PAGE, text="secret words")

    assert post_ocr().json()["success"] is True
    assert "blocks are used" in caplog.text
    assert "secret" not in caplog.text


def test_request_asks_for_strict_json(vllm, post_ocr):
    vllm.content = reply(*PAGE)
    post_ocr(max_tokens=77)
    schema = vllm.request["response_format"]["json_schema"]["schema"]

    assert (vllm.path, vllm.request["max_tokens"]) == ("/v1/chat/completions", 77)
    assert vllm.request["chat_template_kwargs"] == {"enable_thinking": False}
    assert schema["required"] == ["text", "blocks"]
    assert "blockType" in json.dumps(schema)
