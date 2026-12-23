import asyncio
from typing import Protocol

from src.contracts import InferenceFeature, SceneDescriptionResult
from src.contracts.models import MAX_CONFIDENCE, MIN_CONFIDENCE
from src.contracts.results import SceneStatus

from ..runtime.images import decode_data_uri
from ..scene.photo import shrink_photo
from ..scene.reply import SceneReply
from ..scene.settings import SceneSettings
from ..schemas import InferenceRequest


class SceneModel(Protocol):
    def describe(self, image: bytes) -> SceneReply: ...


class SceneHandler:
    """confidence only mirrors the status because the model gives no score"""

    feature = InferenceFeature.SCENE_DESCRIPTION

    def __init__(self, model: SceneModel, settings: SceneSettings):
        self._model = model
        self._cfg = settings
        self.model_name = settings.model_name
        self.model_version = settings.model_version
        self.timeout_seconds = settings.timeout_seconds

    async def predict(self, payload: InferenceRequest) -> SceneDescriptionResult:
        reply = await asyncio.to_thread(self._describe, payload.imageBase64)
        sure = reply.status is SceneStatus.OK

        return SceneDescriptionResult(
            status=reply.status,
            description=reply.text,
            detectedObjects=[],
            confidence=MAX_CONFIDENCE if sure else MIN_CONFIDENCE,
        )

    def _describe(self, data_uri: str) -> SceneReply:
        photo = shrink_photo(
            decode_data_uri(data_uri),
            self._cfg.image_max_side,
            self._cfg.jpeg_quality,
        )

        return self._model.describe(photo)
