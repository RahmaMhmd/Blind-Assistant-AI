import logging
import threading

from src.contracts import ErrorCode

from ..errors.exceptions import ModelServiceError
from .constants import INTENT_FEATURE, TRANSCRIBE_FEATURE
from .factory import build_asr_service, build_intent_service
from .settings import RULES_BACKEND, SpeechSettings

logger = logging.getLogger(__name__)
INTENT_LABEL = "speech-intent"
ASR_LABEL = "speech-asr"


class SpeechRuntime:
    """build each model once on first use and stay unavailable on failure"""

    def __init__(self, settings: SpeechSettings, intent=None, asr=None):
        self.settings = settings
        self._intent = intent
        self._asr = asr
        self._lock = threading.Lock()

    def _get(self, attr: str, build):
        with self._lock:
            if getattr(self, attr) is None:
                try:
                    setattr(self, attr, build(self.settings))
                except Exception as error:
                    logger.error("speech load failed %s %s", type(error).__name__, error if isinstance(error, ValueError) else "")
                    raise ModelServiceError(ErrorCode.SERVICE_UNAVAILABLE) from None
            return getattr(self, attr)

    def intent(self):
        return self._get("_intent", build_intent_service)

    def asr(self):
        return self._get("_asr", build_asr_service)

    def label(self, feature: str) -> str:
        service = self._intent if feature == INTENT_FEATURE else self._asr
        fallback = INTENT_LABEL if feature == INTENT_FEATURE else ASR_LABEL
        return service.engine.name if service else fallback

    @property
    def features(self) -> list[str]:
        cfg = self.settings
        intent_ready = self._intent or (
            cfg.intent_rules_path if cfg.intent_backend == RULES_BACKEND else cfg.intent_model_dir
        )
        found = {INTENT_FEATURE: intent_ready, TRANSCRIBE_FEATURE: self._asr or cfg.asr_model_path}
        return sorted(name for name, ready in found.items() if ready)
