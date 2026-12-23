from http import HTTPStatus

import pytest

from src.contracts import ErrorCode, ErrorResponse

TEXT = "ده مطبخ. فيه ترابيزة قدامك وكرسي على شمالك."


def assert_error(response, code: ErrorCode, status: int):
    body = response.json()

    assert response.status_code == status
    assert set(body) == set(ErrorResponse.model_fields)
    assert body["success"] is False
    assert body["errorCode"] == code.value
    assert body["modelName"] == "scene-qwen3.5-9b"
    assert "data" not in body


@pytest.mark.parametrize(
    ("status", "confidence"),
    [("ok", 1.0), ("bad_photo", 0.0), ("not_sure", 0.0)],
)
def test_each_status_reaches_the_caller(vllm, post_scene, status, confidence):
    vllm.reply(status, f" {TEXT} ")
    response = post_scene()
    body = response.json()

    assert response.status_code == HTTPStatus.OK
    assert body["success"] is True
    assert body["modelName"] == "scene-qwen3.5-9b"
    assert body["data"] == {
        "confidence": confidence,
        "description": TEXT,
        "detectedObjects": [],
        "status": status,
    }


@pytest.mark.parametrize(
    "content",
    [
        '{"status": "ok", "text": "cut',
        "plain words",
        '{"status": "great", "text": "x"}',
        '{"status": "ok", "text": "  "}',
        '{"status": "ok"}',
        '{"status": "ok", "text": "x", "more": 1}',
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
    vllm.reply("ok", TEXT)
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
