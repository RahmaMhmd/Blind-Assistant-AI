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


def reply(*blocks: tuple[str, str]) -> str:
    """the plain words that the model writes"""
    return "\n".join(("# " if kind == "heading" else "") + words for kind, words in blocks)


@pytest.fixture
def small_reader(tmp_path):
    """a program that answers like tesseract with the given lines"""

    def make(*lines: str, confidence: int = 90, broken: bool = False) -> str:
        head = "level page_num block_num par_num line_num word_num left top width height conf text"
        rows = ["\t".join(head.split())]
        for number, line in enumerate(lines, 1):
            for word in line.split():
                rows.append("\t".join(["5", "1", "1", "1", str(number), *["1"] * 5, str(confidence), word]))
        (tmp_path / "table").write_text("\n".join(rows) + "\n", encoding="utf-8")
        program = tmp_path / "reader"
        ending = "exit 3" if broken else f"cat '{tmp_path / 'table'}'"
        program.write_text(f"#!/bin/sh\ncat > /dev/null\n{ending}\n")
        program.chmod(0o755)

        return str(program)

    return make


@pytest.fixture
def post_ocr(vllm, monkeypatch):  # noqa: F811
    """goes through the real default handlers so only the vllm server is fake"""

    def send(**env):
        monkeypatch.setenv("AI_OCR_VLM_BASE_URL", vllm.url)
        monkeypatch.setenv("AI_OCR_LETTERS_COMMAND", "")
        for name, value in env.items():
            monkeypatch.setenv(f"AI_OCR_{name.upper()}", str(value))
        client = TestClient(create_app(ServiceSettings()), raise_server_exceptions=False)

        return client.post(OCR_PATH, json=image_body(content=jpeg()))

    return send
