import pytest

from src.contracts import InferenceFeature
from src.service.handlers.defaults import default_handlers
from src.service.ocr.vlm_client import DEFAULT_MODEL, MODEL_NAME
from src.service.scene.settings import SceneSettings
from src.service.settings import ServiceSettings

QWEN = "Qwen/Qwen3.5-9B"
PADDLE = "PaddlePaddle/PaddleOCR-VL"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for field in ServiceSettings.model_fields:
        monkeypatch.delenv(f"AI_{field.upper()}", raising=False)


@pytest.fixture
def settings():
    return ServiceSettings(_env_file=None)


def test_server_ocr_model_is_the_qwen_the_router_already_serves(settings):
    assert settings.ocr_vlm_model == QWEN
    assert settings.ocr_vlm_model == SceneSettings(_env_file=None).vlm_model
    assert (settings.ocr_model_name, settings.ocr_model_version) == ("ocr-qwen3.5-9b", "fp8")
    assert (DEFAULT_MODEL, MODEL_NAME) == (settings.ocr_vlm_model, settings.ocr_model_name)


def test_paddle_stays_only_in_the_fallback_settings(settings):
    with_paddle = {
        name for name, value in settings.model_dump().items() if "paddle" in str(value).lower()
    }
    assert with_paddle == {
        "ocr_fallback_vlm_model",
        "ocr_fallback_model_name",
        "ocr_fallback_model_version",
    }


def test_layout_engine_reports_the_fallback_model_it_really_runs():
    settings = ServiceSettings(_env_file=None, ocr_engine="layout")
    ocr = next(h for h in default_handlers(settings) if h.feature is InferenceFeature.OCR)
    assert ocr.model_name == settings.ocr_fallback_model_name
    assert ocr.model_version == settings.ocr_fallback_model_version


@pytest.mark.parametrize("fallback", [None, "other/fallback"])
def test_layout_service_never_takes_the_main_model(monkeypatch, fallback):
    from src.ocr_layout import __main__ as layout

    asked = []
    monkeypatch.setattr(layout.uvicorn, "run", lambda *a, **k: None)
    monkeypatch.setattr(layout, "build_pipeline", lambda url, model: asked.append(model))
    monkeypatch.setenv("AI_OCR_VLM_MODEL", QWEN)
    if fallback:
        monkeypatch.setenv("AI_OCR_FALLBACK_VLM_MODEL", fallback)
    layout.main()
    assert asked == [fallback or PADDLE]
