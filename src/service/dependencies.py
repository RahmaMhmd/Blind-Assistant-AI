from fastapi import Request

from .registry import HandlerRegistry
from .settings import ServiceSettings
from .speech.runtime import SpeechRuntime


def get_settings(request: Request) -> ServiceSettings:
    return request.app.state.settings


def get_registry(request: Request) -> HandlerRegistry:
    return request.app.state.registry


def get_speech(request: Request) -> SpeechRuntime:
    return request.app.state.speech
