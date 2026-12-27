import logging
import shutil

import pytest

from src.contracts import InferenceFeature
from src.placement.build import load_sources
from src.service.handlers.defaults import default_handlers
from src.service.handlers.qwen_ocr import reported_name
from src.service.ocr.prompt import load_prompt
from src.service.ocr.settings import OcrModelSettings
from src.service.scene.settings import SceneSettings
from src.service.settings import ServiceSettings

URL = "http://127.0.0.1:1"


def ocr_name(**settings) -> str:
    handlers = default_handlers(ServiceSettings(_env_file=None, **settings))

    return next(h for h in handlers if h.feature is InferenceFeature.OCR).model_name


@pytest.mark.parametrize("engine", [{}, {"ocr_engine": "qwen"}])
def test_empty_settings_keep_the_sample_and_say_it_once(caplog, engine):
    with caplog.at_level(logging.WARNING):
        assert [ocr_name(**engine), ocr_name(**engine)] == ["ocr-fake"] * 2

    assert [r.getMessage() for r in caplog.records] == [
        "ocr uses sample answers because AI_OCR_VLM_BASE_URL is empty"
    ]


def test_filled_settings_make_qwen_the_default(monkeypatch, caplog):
    monkeypatch.setenv("AI_OCR_VLM_BASE_URL", URL)

    assert ocr_name() == "ocr-qwen3.5-9b"
    assert not caplog.records


@pytest.mark.parametrize(
    ("engine", "name"), [("fixture", "ocr-fake"), ("layout", "ocr-paddleocr-vl")]
)
def test_a_chosen_engine_wins_over_filled_settings(monkeypatch, engine, name):
    monkeypatch.setenv("AI_OCR_VLM_BASE_URL", URL)

    assert ocr_name(ocr_engine=engine) == name


def test_prompt_changed_without_its_hash_is_refused(tmp_path):
    path = OcrModelSettings().prompt_path
    assert load_prompt(path)

    for name in ("prompt.txt", "prompt.sha256"):
        shutil.copy(path.with_name(name), tmp_path)
    with (tmp_path / "prompt.txt").open("a") as file:
        file.write("more")

    with pytest.raises(ValueError, match="sha256"):
        load_prompt(tmp_path / "prompt.txt")


def test_registry_matches_the_service():
    features = load_sources().features
    model = OcrModelSettings()
    server = features["ocr"]
    layout = ServiceSettings(_env_file=None).ocr_fallback_model_name

    assert model.vlm_model == SceneSettings().vlm_model
    assert reported_name(model.vlm_model) == f"ocr-{server.primary.name}"
    assert server.primary.version == model.model_version
    assert layout == f"ocr-{server.fallback.name}"
    assert features["ocr_offline"].primary.name == "paddleocr-ppocrv5-arabic-mobile"
