import time
from http import HTTPStatus

import pytest

from src.contracts import ErrorCode
from src.service.speech.constants import API_PREFIX, AUDIO_FIELD, MAX_AUDIO_SECONDS, TRANSCRIBE_ROUTE
from tests.speech.conftest import STUB_NAME, STUB_TEXT, STUB_VERSION, StubAsr
from tests.speech.support import encode, smoke_settings, tone

URL = f"{API_PREFIX}{TRANSCRIBE_ROUTE}"
RESPONSE_KEYS = {"transcript", "language", "confidence", "model", "modelVersion", "latencyMs"}
SHORT_SECONDS = 2


def upload(client, data: bytes, **form):
    return client.post(URL, files={AUDIO_FIELD: ("clip.wav", data)}, data=form)


@pytest.fixture
def wav():
    return encode(tone(SHORT_SECONDS))


def test_wav_returns_the_documented_shape(make_speech_client, wav):
    body = upload(make_speech_client(), wav).json()

    assert set(body) == RESPONSE_KEYS
    assert (body["transcript"], body["model"], body["modelVersion"]) == (STUB_TEXT, STUB_NAME, STUB_VERSION)
    assert body["confidence"] is None
    assert body["latencyMs"] >= 0


def test_ogg_opus_is_accepted(make_speech_client):
    data = encode(tone(SHORT_SECONDS), fmt="OGG", subtype="OPUS")

    assert upload(make_speech_client(), data).status_code == HTTPStatus.OK


@pytest.mark.parametrize("sent,expected", [("ar-EG", "ar"), ("en-US", "en"), ("en", "en")])
def test_language_is_mapped_for_the_model(make_speech_client, stub_asr, wav, sent, expected):
    upload(make_speech_client(), wav, language=sent)

    assert stub_asr.calls[-1][1] == expected


def test_no_language_lets_the_model_detect(make_speech_client, stub_asr, wav):
    upload(make_speech_client(), wav)

    assert stub_asr.calls[-1][1] is None


def test_bad_language_is_a_validation_error(make_speech_client, assert_error_shape, wav):
    response = upload(make_speech_client(), wav, language="fr-FR")

    assert_error_shape(response, HTTPStatus.BAD_REQUEST, ErrorCode.VALIDATION_FAILED.value)


def test_too_long_uses_file_too_large(make_speech_client, assert_error_shape):
    response = upload(make_speech_client(), encode(tone(MAX_AUDIO_SECONDS + 1)))

    assert_error_shape(response, HTTPStatus.REQUEST_ENTITY_TOO_LARGE, ErrorCode.FILE_TOO_LARGE.value)


def test_byte_cap_uses_file_too_large(make_speech_client, assert_error_shape, wav):
    client = make_speech_client(smoke_settings(max_audio_bytes=100))

    assert_error_shape(upload(client, wav), HTTPStatus.REQUEST_ENTITY_TOO_LARGE, ErrorCode.FILE_TOO_LARGE.value)


def test_garbage_uses_bad_request(make_speech_client, assert_error_shape):
    assert_error_shape(
        upload(make_speech_client(), b"garbage" * 40), HTTPStatus.BAD_REQUEST, ErrorCode.BAD_REQUEST.value
    )


def test_missing_audio_field_is_a_validation_error(make_speech_client, assert_error_shape):
    response = make_speech_client().post(URL, data={"language": "ar-EG"})

    assert_error_shape(response, HTTPStatus.BAD_REQUEST, ErrorCode.VALIDATION_FAILED.value)


def test_unconfigured_model_is_unavailable(make_speech_client, assert_error_shape, wav):
    response = upload(make_speech_client(asr=None), wav)

    assert_error_shape(response, HTTPStatus.SERVICE_UNAVAILABLE, ErrorCode.SERVICE_UNAVAILABLE.value)


def test_slow_model_times_out(make_speech_client, assert_error_shape, wav):
    slow = StubAsr()
    slow.transcribe = lambda audio, language: time.sleep(0.5)
    client = make_speech_client(smoke_settings(asr_timeout_seconds=0.05), asr=slow)

    assert_error_shape(upload(client, wav), HTTPStatus.GATEWAY_TIMEOUT, ErrorCode.REQUEST_TIMEOUT.value)
