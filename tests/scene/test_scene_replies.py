from http import HTTPStatus

import pytest

from src.contracts import ErrorCode, ErrorResponse

TABLE, CHAIR = [" Table ", 500, 700], ["chair", 100, 500]
KITCHEN = "ده مطبخ. قدامك ترابيزة، وعلى شمالك كرسي."


def assert_error(response, code: ErrorCode, status: int):
    body = response.json()

    assert response.status_code == status
    assert set(body) == set(ErrorResponse.model_fields)
    assert body["success"] is False
    assert body["errorCode"] == code.value
    assert body["modelName"] == "scene-qwen3.5-9b"
    assert "data" not in body


@pytest.mark.parametrize(
    ("status", "public", "confidence", "said"),
    [
        ("ok", "ok", 1.0, KITCHEN),
        ("blurry", "bad_photo", 0.0, "الصورة مهزوزة ومش واضحة. ثبت الموبايل وصورها تاني."),
        ("not_sure", "not_sure", 0.0, "مش متأكد ده مكان إيه. قدامك ترابيزة، وعلى شمالك كرسي."),
    ],
)
def test_each_status_reaches_the_caller(vllm, post_scene, status, public, confidence, said):
    vllm.reply(status, things=[TABLE, CHAIR])
    response = post_scene()
    body = response.json()

    assert response.status_code == HTTPStatus.OK
    assert body["success"] is True
    assert body["modelName"] == "scene-qwen3.5-9b"
    assert body["data"] == {
        "confidence": confidence,
        "description": said,
        "detectedObjects": ["ترابيزة", "كرسي"],
        "status": public,
    }


@pytest.mark.parametrize(
    "content",
    [
        '{"status": "ok", "place": "cut',
        "plain words",
        '{"status": "ok"}',
        '{"status": "great", "place": "kitchen", "hazards": [], "things": []}',
        '{"status": "ok", "place": "moon", "hazards": [], "things": []}',
        '{"status": "ok", "place": "kitchen", "hazards": [], "things": [], "more": 1}',
        '{"status": "ok", "place": "kitchen", "hazards": [["car", 1]], "things": []}',
        None,
    ],
)
def test_broken_reply_is_an_error(vllm, post_scene, content):
    vllm.content = content

    assert_error(post_scene(), ErrorCode.INTERNAL_SERVER_ERROR, 500)


@pytest.mark.parametrize("raw", [b"not json", b"{}", b"[]"])
def test_broken_envelope_is_an_error(vllm, post_scene, raw):
    vllm.raw = raw

    assert_error(post_scene(), ErrorCode.INTERNAL_SERVER_ERROR, 500)


def test_slow_server_times_out(vllm, post_scene):
    vllm.reply("ok")
    vllm.delay = 0.6
    response = post_scene(timeout_seconds=0.2)

    assert_error(response, ErrorCode.REQUEST_TIMEOUT, HTTPStatus.GATEWAY_TIMEOUT)


def test_server_down_is_unavailable(vllm, post_scene):
    vllm.close()

    assert_error(
        post_scene(),
        ErrorCode.SERVICE_UNAVAILABLE,
        HTTPStatus.SERVICE_UNAVAILABLE,
    )


def test_server_error_is_unavailable(vllm, post_scene):
    vllm.status = 500

    assert_error(
        post_scene(),
        ErrorCode.SERVICE_UNAVAILABLE,
        HTTPStatus.SERVICE_UNAVAILABLE,
    )
