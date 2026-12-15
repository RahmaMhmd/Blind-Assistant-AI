from fastapi import Request

from .registry import HandlerRegistry
from .runtime.quality_gate import QualityGate
from .settings import ServiceSettings
from .speech.runtime import SpeechRuntime


def get_settings(request: Request) -> ServiceSettings:
    return request.app.state.settings


def get_registry(request: Request) -> HandlerRegistry:
    return request.app.state.registry


def get_speech(request: Request) -> SpeechRuntime:
    return request.app.state.speech


def get_quality_gate(request: Request) -> QualityGate | None:
    return request.app.state.quality_gate