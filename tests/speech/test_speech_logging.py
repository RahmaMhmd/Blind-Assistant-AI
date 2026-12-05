import logging

from src.service.speech.constants import API_PREFIX, AUDIO_FIELD, CLASSIFY_ROUTE, TRANSCRIBE_ROUTE
from tests.speech.conftest import STUB_TEXT
from tests.speech.support import encode, smoke_cases, tone

CLASSIFY_URL = f"{API_PREFIX}{CLASSIFY_ROUTE}"
TRANSCRIBE_URL = f"{API_PREFIX}{TRANSCRIBE_ROUTE}"
CASE = next(c for c in smoke_cases() if c["intent"] == "READ_DOCUMENT")


def classify(client, text, **extra):
    return client.post(CLASSIFY_URL, json={"text": text, "language": "ar-EG", **extra})


def test_logs_do_not_contain_the_text(make_speech_client, caplog):
    caplog.set_level(logging.DEBUG)
    classify(make_speech_client(), CASE["text"], correlationId="c-3")

    assert "c-3" in caplog.text
    assert CASE["text"] not in caplog.text
    assert CASE["text"].split()[0] not in caplog.text


def test_unsafe_correlation_id_is_not_logged(make_speech_client, caplog):
    caplog.set_level(logging.INFO)
    classify(make_speech_client(), "x", correlationId="bad id\nforged line")

    assert "forged" not in caplog.text


def test_transcript_is_never_logged(make_speech_client, caplog):
    wav = encode(tone(1))
    caplog.set_level(logging.DEBUG)
    make_speech_client().post(TRANSCRIBE_URL, files={AUDIO_FIELD: ("clip.wav", wav)})

    assert STUB_TEXT not in caplog.text
    assert "transcribe request=" in caplog.text
