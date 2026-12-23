import logging
from functools import cache

from src.contracts import InferenceFeature

from ..ocr.settings import OcrModelSettings
from ..scene.settings import SceneSettings
from ..scene.vlm_client import VlmSceneClient
from ..settings import ServiceSettings
from .base import ModelHandler
from .fixture_handler import FixtureHandler
from .layout_client import LayoutOcrEngine
from .ocr import OcrHandler
from .qwen_ocr import QwenOcrEngine
from .scene import SceneHandler

logger = logging.getLogger(__name__)


def default_handlers(
    settings: ServiceSettings | None = None,
) -> list[ModelHandler]:
    cfg = settings or ServiceSettings()

    return [_handler(feature, cfg) for feature in InferenceFeature]


@cache
def _say_ocr_is_sample(missing: str) -> None:
    logger.warning("ocr uses sample answers because %s is empty", missing)


def _qwen_ocr(cfg: ServiceSettings) -> OcrHandler | None:
    model = OcrModelSettings()
    missing = model.missing()

    if missing:
        _say_ocr_is_sample(" and ".join(missing))
        return None

    engine = QwenOcrEngine(model, cfg.ocr_timeout_seconds)

    return OcrHandler(engine, engine.model_name, model.model_version)


def _handler(feature: InferenceFeature, cfg: ServiceSettings) -> ModelHandler:
    if feature is InferenceFeature.OCR and cfg.ocr_engine == "layout":
        engine = LayoutOcrEngine(cfg.ocr_layout_url, cfg.ocr_timeout_seconds)

        return OcrHandler(
            engine, cfg.ocr_fallback_model_name, cfg.ocr_fallback_model_version
        )

    if feature is InferenceFeature.OCR and cfg.ocr_engine == "qwen":
        qwen = _qwen_ocr(cfg)

        if qwen:
            return qwen

    if feature is InferenceFeature.SCENE_DESCRIPTION:
        scene = SceneSettings()

        return SceneHandler(VlmSceneClient(scene), scene)

    return FixtureHandler(
        feature,
        model_suffix=cfg.fake_model_suffix,
        model_version=cfg.fake_model_version,
    )