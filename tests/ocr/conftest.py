import json

import pytest
from fastapi.testclient import TestClient

from src.contracts import InferenceFeature
from src.service.handlers import defaults
from src.service.main import create_app
from src.service.ocr.settings import OcrModelSettings
from src.service.routes.paths import infer_path
from src.service.settings import ServiceSettings
from tests.helpers import image_body
from tests.scene.conftest import jpeg, vllm  # noqa: F401

OCR_PATH = infer_path(InferenceFeature.OCR)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for cls in (ServiceSettings, OcrModelSettings):
        for field in cls.model_fields:
            monkeypatch.delenv(cls.model_config["env_prefix"] + field.upper(), raising=False)
    defaults._say_ocr_is_sample.cache_clear()


def reply(*blocks: tuple[str, str], text: str | None = None) -> str:
    joined = "\n".join(words for _, words in blocks) if text is None else text
    items = [{"blockType": kind, "text": words} for kind, words in blocks]

    return json.dumps({"text": joined, "blocks": items}, ensure_ascii=False)


@pytest.fixture
def post_ocr(vllm, monkeypatch):  # noqa: F811
    """goes through the real default handlers so only the vllm server is fake"""

    def send(**env):
        monkeypatch.setenv("AI_OCR_VLM_BASE_URL", vllm.url)
        for name, value in env.items():
            monkeypatch.setenv(f"AI_OCR_{name.upper()}", str(value))
        client = TestClient(create_app(ServiceSettings()), raise_server_exceptions=False)

        return client.post(OCR_PATH, json=image_body(content=jpeg()))

    return send
