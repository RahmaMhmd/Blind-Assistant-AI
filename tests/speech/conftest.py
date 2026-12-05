import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.service.main import create_app
from src.service.speech.asr_service import AsrService
from src.service.speech.asr_types import Transcript
from src.service.speech.factory import build_intent_service
from src.service.speech.runtime import SpeechRuntime
from src.service.speech.settings import SpeechSettings
from tests.service.conftest import assert_error_shape  # noqa: F401
from tests.speech.support import smoke_settings

STUB_NAME = "stub-asr"
STUB_VERSION = "0.0.1"
STUB_TEXT = "stub transcript"


class StubAsr:
    name = STUB_NAME
    version = STUB_VERSION

    def __init__(self, text: str = STUB_TEXT, language: str = "ar"):
        self.calls: list[tuple[int, str | None]] = []
        self._text = text
        self._language = language

    def transcribe(self, audio: np.ndarray, language):
        self.calls.append((len(audio), language))
        return Transcript(self._text, self._language, None)


@pytest.fixture
def stub_asr():
    return StubAsr()


@pytest.fixture
def make_speech_client(stub_asr):
    def build(settings: SpeechSettings | None = None, intent=None, asr="default"):
        cfg = settings or smoke_settings()
        engine = stub_asr if asr == "default" else asr
        service = AsrService(engine, None) if engine else None
        runtime = SpeechRuntime(cfg, intent=intent, asr=service)
        return TestClient(create_app(speech=runtime), raise_server_exceptions=False)

    return build


@pytest.fixture
def intent_service():
    return build_intent_service(smoke_settings())
