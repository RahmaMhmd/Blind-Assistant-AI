import time
from http import HTTPStatus

import pytest

from src.contracts import ErrorCode
from src.service.speech.constants import API_PREFIX, CLASSIFY_ROUTE, CORRELATION_HEADER, MAX_TEXT_CHARS
from tests.speech.support import smoke_cases, smoke_settings

URL = f"{API_PREFIX}{CLASSIFY_ROUTE}"
BACKEND_KEYS = {
    "intent", "confidence", "entities", "requiresClarification", "suggestedResponse", "isSupported",
}
SUPPORTED_CASE = next(c for c in smoke_cases() if c["intent"] == "READ_DOCUMENT")
UNSUPPORTED_CASE = next(c for c in smoke_cases() if c["intent"] == "UNKNOWN")


def post(client, text, language="ar-EG", **extra):
    return client.post(URL, json={"text": text, "language": language, **extra})


def test_response_has_exactly_the_backend_shape(make_speech_client):
    body = post(make_speech_client(), SUPPORTED_CASE["text"], correlationId="c-1").json()

    assert set(body) == BACKEND_KEYS
    assert body["intent"] == SUPPORTED_CASE["intent"]
    assert body["isSupported"] is True
    assert body["confidence"] is None
    assert body["suggestedResponse"] is None


def test_backend_headers_are_accepted(make_speech_client):
    headers = {"Authorization": "Bearer key", "X-API-Key": "key", CORRELATION_HEADER: "c-2"}
    response = make_speech_client().post(URL, json={"text": "x", "language": "en-US"}, headers=headers)

    assert response.status_code == HTTPStatus.OK


def test_out_of_scope_is_unknown_and_unsupported(make_speech_client):
    body = post(make_speech_client(), UNSUPPORTED_CASE["text"]).json()

    assert body["intent"] == "UNKNOWN"
    assert body["isSupported"] is False


def test_missing_destination_sets_clarification(make_speech_client):
    case = next(c for c in smoke_cases() if c["missing"])
    body = post(make_speech_client(), case["text"]).json()

    assert body["requiresClarification"] is True
    assert body["entities"] == {"missing": [case["missing"]]}


@pytest.mark.parametrize("language", ["fr-FR", "", "AR-EG"])
def test_bad_language_is_a_validation_error(make_speech_client, assert_error_shape, language):
    response = post(make_speech_client(), "x", language=language)

    assert_error_shape(response, HTTPStatus.BAD_REQUEST, ErrorCode.VALIDATION_FAILED.value)


@pytest.mark.parametrize("text", ["", "   ", "a" * (MAX_TEXT_CHARS + 1)])
def test_bad_text_is_a_validation_error(make_speech_client, assert_error_shape, text):
    assert_error_shape(
        post(make_speech_client(), text), HTTPStatus.BAD_REQUEST, ErrorCode.VALIDATION_FAILED.value
    )


def test_missing_field_is_a_validation_error(make_speech_client, assert_error_shape):
    response = make_speech_client().post(URL, json={"language": "ar-EG"})

    assert_error_shape(response, HTTPStatus.BAD_REQUEST, ErrorCode.VALIDATION_FAILED.value)


def test_unconfigured_service_is_unavailable(make_speech_client, assert_error_shape):
    client = make_speech_client(smoke_settings(intent_rules_path=None))

    assert_error_shape(
        post(client, "x"), HTTPStatus.SERVICE_UNAVAILABLE, ErrorCode.SERVICE_UNAVAILABLE.value
    )


def test_slow_engine_times_out_inside_the_backend_budget(
    make_speech_client, intent_service, assert_error_shape, monkeypatch
):
    monkeypatch.setattr(intent_service.engine, "classify", lambda *a: time.sleep(0.5))
    client = make_speech_client(smoke_settings(intent_timeout_seconds=0.05), intent=intent_service)

    assert_error_shape(
        post(client, "x"), HTTPStatus.GATEWAY_TIMEOUT, ErrorCode.REQUEST_TIMEOUT.value
    )


def test_default_timeout_stays_under_the_backend_4000_ms():
    assert smoke_settings().intent_timeout_seconds < 4.0
