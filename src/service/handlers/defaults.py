from src.contracts import InferenceFeature

from ..scene.settings import SceneSettings
from ..scene.vlm_client import VlmSceneClient
from ..settings import ServiceSettings
from .base import ModelHandler
from .fixture_handler import FixtureHandler
from .layout_client import LayoutOcrEngine
from .ocr import OcrHandler
from .scene import SceneHandler


def default_handlers(
    settings: ServiceSettings | None = None,
) -> list[ModelHandler]:
    cfg = settings or ServiceSettings()

    return [_handler(feature, cfg) for feature in InferenceFeature]


def _handler(feature: InferenceFeature, cfg: ServiceSettings) -> ModelHandler:
    if feature is InferenceFeature.OCR and cfg.ocr_engine == "layout":
        engine = LayoutOcrEngine(cfg.ocr_layout_url, cfg.ocr_timeout_seconds)

        return OcrHandler(
            engine, cfg.ocr_fallback_model_name, cfg.ocr_fallback_model_version
        )

    if feature is InferenceFeature.SCENE_DESCRIPTION:
        scene = SceneSettings()

        return SceneHandler(VlmSceneClient(scene), scene)

    return FixtureHandler(
        feature,
        model_suffix=cfg.fake_model_suffix,
        model_version=cfg.fake_model_version,
    )