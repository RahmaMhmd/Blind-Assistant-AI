import time

import numpy as np

from .asr_types import AsrEngine
from .constants import LANGUAGE_CODES, MS_PER_SECOND
from .repetition_guard import trim_word_repeats
from .schemas import TranscribeResponse


class AsrService:
    def __init__(self, engine: AsrEngine, postprocess, max_word_repeats: int | None = None):
        self.engine = engine
        self._postprocess = postprocess
        self._max_word_repeats = max_word_repeats

    def transcribe(self, audio: np.ndarray, language: str | None) -> TranscribeResponse:
        code = LANGUAGE_CODES.get(language) if language else None
        started = time.perf_counter()
        result = self.engine.transcribe(audio, code)
        elapsed = (time.perf_counter() - started) * MS_PER_SECOND
        text = self._postprocess(result.text) if self._postprocess else result.text
        if self._max_word_repeats is not None:
            text = trim_word_repeats(text, self._max_word_repeats)

        return TranscribeResponse(
            transcript=text,
            language=result.language,
            confidence=result.confidence,
            model=self.engine.name,
            modelVersion=self.engine.version,
            latencyMs=elapsed,
        )
