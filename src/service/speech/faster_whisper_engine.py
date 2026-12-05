import numpy as np

from .asr_types import Transcript
from .constants import AUDIO_SAMPLE_RATE
from .repetition_guard import token_limit_for_audio
from .serving_card import ServingCard
from .settings import SpeechSettings

TASK = "transcribe"


class FasterWhisperEngine:
    def __init__(
        self,
        model_path: str,
        card: ServingCard,
        device: str,
        compute_type: str,
        max_tokens_per_second: float | None = None,
        min_max_tokens: int | None = None,
        sample_rate: int = AUDIO_SAMPLE_RATE,
    ):
        from faster_whisper import WhisperModel

        defaults = SpeechSettings() if (max_tokens_per_second is None or min_max_tokens is None) else None
        self.name = card.name
        self.version = card.version
        self._max_tokens_per_second = (
            defaults.asr_max_tokens_per_second if max_tokens_per_second is None else max_tokens_per_second
        )
        self._min_max_tokens = (
            defaults.asr_min_max_tokens if min_max_tokens is None else min_max_tokens
        )
        self._sample_rate = sample_rate
        self._model = WhisperModel(model_path, device=device, compute_type=compute_type)

    def transcribe(self, audio: np.ndarray, language: str | None) -> Transcript:
        max_tokens = token_limit_for_audio(
            len(audio),
            self._sample_rate,
            self._max_tokens_per_second,
            self._min_max_tokens,
        )
        segments, info = self._model.transcribe(
            audio,
            language=language,
            task=TASK,
            max_new_tokens=max_tokens,
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        return Transcript(text, info.language, None)
