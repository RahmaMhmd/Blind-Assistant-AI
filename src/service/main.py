from fastapi import FastAPI

from .errors.handlers import register_error_handlers
from .handlers.defaults import default_handlers
from .registry import HandlerRegistry
from .routes import health, infer
from .routes import speech as speech_routes
from .runtime.context import RequestContextMiddleware
from .settings import ServiceSettings
from .speech.runtime import SpeechRuntime
from .speech.settings import SpeechSettings


def create_app(
    settings: ServiceSettings | None = None,
    registry: HandlerRegistry | None = None,
    speech: SpeechRuntime | None = None,
) -> FastAPI:
    """build fastapi app and error handlers"""
    settings = settings or ServiceSettings()

    app = FastAPI(
        title=settings.service_name,
        version=settings.service_version,
    )

    app.state.settings = settings
    app.state.registry = registry or HandlerRegistry(default_handlers(settings))
    app.state.speech = speech or SpeechRuntime(SpeechSettings())

    app.add_middleware(RequestContextMiddleware)
    register_error_handlers(app)

    app.include_router(health.router)
    app.include_router(infer.router)
    app.include_router(speech_routes.router)

    return app


app = create_app()
