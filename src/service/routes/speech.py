import asyncio
import logging

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from src.contracts import ErrorCode
from src.contracts.patterns import REQUEST_ID_PATTERN

from ..dependencies import get_speech
from ..errors.docs import ERROR_RESPONSES
from ..errors.exceptions import ModelServiceError
from ..runtime.context import elapsed_ms, ensure_context
from ..runtime.guards import with_deadline
from ..speech.audio_input import decode_audio
from ..speech.constants import (
    API_PREFIX,
    AUDIO_FIELD,
    CLASSIFY_ROUTE,
    CORRELATION_HEADER,
    INTENT_FEATURE,
    TRANSCRIBE_FEATURE,
    TRANSCRIBE_ROUTE,
)
from ..speech.runtime import SpeechRuntime
from ..speech.schemas import ClassifyRequest, ClassifyResponse, TranscribeResponse, check_language

logger = logging.getLogger(__name__)
router = APIRouter(prefix=API_PREFIX)
UNTRUSTED_ID = "invalid"


def _correlation(request: Request, body_value: str | None = None) -> str:
    value = request.headers.get(CORRELATION_HEADER) or body_value or ""
    return value if REQUEST_ID_PATTERN.match(value) else UNTRUSTED_ID


@router.post(
    CLASSIFY_ROUTE,
    response_model=ClassifyResponse,
    responses=ERROR_RESPONSES,
    description="Out of MVP: intent classification runs on the phone per DEC-voice-01.",
)
async def classify(
    payload: ClassifyRequest,
    request: Request,
    runtime: SpeechRuntime = Depends(get_speech),
) -> ClassifyResponse:
    work = asyncio.to_thread(lambda: runtime.intent().classify(payload.text, payload.language))
    label = runtime.label(INTENT_FEATURE)
    result = await with_deadline(work, runtime.settings.intent_timeout_seconds, label)

    logger.info(
        "intent request=%s correlation=%s intent=%s supported=%s ms=%.0f",
        ensure_context(request),
        _correlation(request, payload.correlationId),
        result.intent,
        result.isSupported,
        elapsed_ms(request),
    )
    return result


@router.post(TRANSCRIBE_ROUTE, response_model=TranscribeResponse, responses=ERROR_RESPONSES)
async def transcribe(
    request: Request,
    audio: UploadFile = File(alias=AUDIO_FIELD),
    language: str | None = Form(default=None),
    runtime: SpeechRuntime = Depends(get_speech),
) -> TranscribeResponse:
    if language is not None:
        try:
            check_language(language)
        except ValueError as error:
            raise ModelServiceError(ErrorCode.VALIDATION_FAILED, [str(error)]) from None

    limit = runtime.settings.max_audio_bytes
    data = await audio.read(limit + 1)
    samples = await asyncio.to_thread(decode_audio, data, limit)

    work = asyncio.to_thread(lambda: runtime.asr().transcribe(samples, language))
    label = runtime.label(TRANSCRIBE_FEATURE)
    result = await with_deadline(work, runtime.settings.asr_timeout_seconds, label)

    logger.info(
        "transcribe request=%s correlation=%s model=%s model_ms=%.0f total_ms=%.0f",
        ensure_context(request),
        _correlation(request),
        result.model,
        result.latencyMs,
        elapsed_ms(request),
    )
    return result
