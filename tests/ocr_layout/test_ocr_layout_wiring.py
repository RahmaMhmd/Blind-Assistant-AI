import asyncio
import json

import pytest

from src.contracts import ErrorCode, InferenceFeature
from src.service.errors.exceptions import ModelServiceError
from src.service.handlers import layout_client
from src.service.handlers.defaults import default_handlers
from src.service.handlers.layout_client import LayoutOcrEngine
from src.service.handlers.ocr import OcrHandler, OcrLine
from src.service.schemas import InferenceRequest
from src.service.settings import ServiceSettings
from tests.helpers import image_body


class FakeResponse:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_urlopen(payload: dict):
    def open_(request, timeout):
        fake_urlopen.request = request
        fake_urlopen.timeout = timeout
        return FakeResponse(json.dumps(payload).encode())

    return open_


def test_handler_puts_block_kinds_into_result():
    engine_lines = [OcrLine("عنوان", 0.9, "heading"), OcrLine("فقرة", 0.7, "paragraph")]
    handler = OcrHandler(type("E", (), {"read": lambda self, image: engine_lines})(), "m", "v")

    result = asyncio.run(handler.predict(InferenceRequest(**image_body())))

    assert [(b.blockType, b.text) for b in result.blocks] == [("heading", "عنوان"), ("paragraph", "فقرة")]
    assert result.extractedText == "عنوان\nفقرة"


def test_layout_engine_maps_service_blocks_to_lines(monkeypatch):
    monkeypatch.setattr(layout_client.urllib.request, "urlopen", fake_urlopen({
        "blocks": [{"blockType": "heading", "text": "عنوان"}, {"blockType": "paragraph", "text": "نص"}],
        "confidence": 0.8,
    }))
    engine = LayoutOcrEngine("http://127.0.0.1:8100/", timeout_seconds=5)

    lines = engine.read(b"img")

    assert lines == [OcrLine("عنوان", 0.8, "heading"), OcrLine("نص", 0.8, "paragraph")]
    assert fake_urlopen.request.full_url == "http://127.0.0.1:8100/layout"
    assert fake_urlopen.request.get_method() == "POST"
    assert fake_urlopen.timeout == 5


def test_layout_engine_maps_connection_failure_to_service_unavailable(monkeypatch):
    def down(request, timeout):
        raise OSError("connection refused")

    monkeypatch.setattr(layout_client.urllib.request, "urlopen", down)

    with pytest.raises(ModelServiceError) as caught:
        LayoutOcrEngine("http://127.0.0.1:8100", 5).read(b"img")

    assert caught.value.error_code is ErrorCode.SERVICE_UNAVAILABLE


def test_layout_engine_maps_bad_body_to_service_unavailable(monkeypatch):
    monkeypatch.setattr(layout_client.urllib.request, "urlopen", fake_urlopen({"unexpected": 1}))

    with pytest.raises(ModelServiceError) as caught:
        LayoutOcrEngine("http://127.0.0.1:8100", 5).read(b"img")

    assert caught.value.error_code is ErrorCode.SERVICE_UNAVAILABLE


def test_default_engine_is_still_fixture():
    handlers = {h.feature: h for h in default_handlers(ServiceSettings())}

    assert handlers[InferenceFeature.OCR].model_name == "ocr-fake"


def test_layout_engine_is_selected_by_setting():
    settings = ServiceSettings(ocr_engine="layout")
    handlers = {h.feature: h for h in default_handlers(settings)}

    assert isinstance(handlers[InferenceFeature.OCR], OcrHandler)
    assert handlers[InferenceFeature.OCR].model_name == "ocr-paddleocr-vl"
    assert handlers[InferenceFeature.VOICE_COMMAND].model_name.endswith("-fake")