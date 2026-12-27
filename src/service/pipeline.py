from fastapi import Request

from src.contracts import (
    InferenceFeature,
    SuccessResponse,
    validate_feature_payload,
)

from .registry import HandlerRegistry
from .runtime.context import elapsed_ms, ensure_context
from .runtime.guards import ensure_confident, with_deadline
from .runtime.images import decode_data_uri
from .runtime.quality_gate import QualityGate
from .schemas import InferenceRequest
from .settings import ServiceSettings


async def run_inference(
    request: Request,
    feature: InferenceFeature,
    payload: InferenceRequest,
    registry: HandlerRegistry,
    settings: ServiceSettings,
    quality_gate: QualityGate | None = None,
) -> SuccessResponse:
    """check input and run model handler"""
    validate_feature_payload(
        feature,
        image_base64=payload.imageBase64,
        user_speech=payload.userSpeech,
        max_image_bytes=settings.max_image_bytes,
    )

    if quality_gate is not None and payload.imageBase64 is not None:
        quality_gate.check(feature, decode_data_uri(payload.imageBase64))

    handler = registry.resolve(feature)

    timeout = (
        settings.ocr_timeout_seconds
        if feature == InferenceFeature.OCR
        else getattr(handler, "timeout_seconds", settings.request_timeout_seconds)
    )

    result = await with_deadline(
        handler.predict(payload),
        timeout,
        handler.model_name,
    )

    # a scene reply explains its own doubt with a status
    if feature is not InferenceFeature.SCENE_DESCRIPTION:
        ensure_confident(result, settings.min_confidence, handler.model_name)

    return SuccessResponse(
        requestId=ensure_context(request),
        modelName=handler.model_name,
        modelVersion=handler.model_version,
        processingTimeMs=elapsed_ms(request),
        data=result.model_dump(mode="json"),
    )