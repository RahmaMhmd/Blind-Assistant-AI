from fastapi import APIRouter, Depends

from src.contracts import contract_version

from ..dependencies import get_registry, get_settings, get_speech
from ..registry import HandlerRegistry
from ..schemas import HealthResponse
from ..settings import ServiceSettings
from ..speech.runtime import SpeechRuntime
from .paths import HEALTH_PATH

router = APIRouter()


@router.get(HEALTH_PATH, response_model=HealthResponse)
async def health(
    registry: HandlerRegistry = Depends(get_registry),
    settings: ServiceSettings = Depends(get_settings),
    speech: SpeechRuntime = Depends(get_speech),
) -> HealthResponse:
    return HealthResponse(
        service=settings.service_name,
        version=settings.service_version,
        contractVersion=contract_version(),
        features=registry.features,
        speechFeatures=speech.features,
    )
