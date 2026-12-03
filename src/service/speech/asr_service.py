import time

import numpy as np

from .asr_types import AsrEngine
from .constants import LANGUAGE_CODES, MS_PER_SECOND
from .schemas import TranscribeResponse


class AsrService:
    """latencyMs covers the model only, from audio array to transcript"""

    def __init__(self, engine: AsrEngine, postprocess):
        self.engine = engine
        self._postprocess = postprocess

    def transcribe(self, audio: np.ndarray, language: str | None) -> TranscribeResponse:
        code = LANGUAGE_CODES.get(language) if language else None
        started = time.perf_counter()
        result = self.engine.transcribe(audio, code)
        elapsed = (time.perf_counter() - started) * MS_PER_SECOND
        text = self._postprocess(result.text) if self._postprocess else result.text

        return TranscribeResponse(
            transcript=text,
            language=result.language,
            confidence=result.confidence,
            model=self.engine.name,
            modelVersion=self.engine.version,
            latencyMs=elapsed,
        )
