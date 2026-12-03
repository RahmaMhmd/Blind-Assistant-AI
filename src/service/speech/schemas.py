from typing import Any

from pydantic import BaseModel, Field, field_validator

from src.contracts.models import MAX_CONFIDENCE, MIN_CONFIDENCE, StrictModel

from .constants import LANGUAGE_CODES, MAX_TEXT_CHARS

Confidence = Field(default=None, ge=MIN_CONFIDENCE, le=MAX_CONFIDENCE)


def check_language(value: str) -> str:
    if value not in LANGUAGE_CODES:
        raise ValueError(f"language must be one of {sorted(LANGUAGE_CODES)}")
    return value


class ClassifyRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    language: str
    correlationId: str | None = None

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text is blank")
        return value

    _language = field_validator("language")(check_language)


class ClassifyResponse(StrictModel):
    intent: str
    confidence: float | None = Confidence
    entities: dict[str, Any]
    requiresClarification: bool
    suggestedResponse: str | None = None
    isSupported: bool


class TranscribeResponse(StrictModel):
    transcript: str
    language: str
    confidence: float | None = Confidence
    model: str
    modelVersion: str
    latencyMs: float
