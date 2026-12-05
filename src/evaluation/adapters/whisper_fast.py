import time
from pathlib import Path

from src.service.speech.repetition_guard import token_limit_for_audio, trim_word_repeats
from src.service.speech.settings import SpeechSettings

from .audio import load_mono

TRANSCRIBE = "transcribe"


class FasterWhisperAdapter:
    def __init__(
        self,
        name: str,
        task: str,
        model_dir: str,
        language: str,
        sampling_rate: int,
        device: str = "cpu",
        compute_type: str = "int8",
        use_repetition_guard: bool = False,
        max_tokens_per_second: float | None = None,
        min_max_tokens: int | None = None,
        max_word_repeats: int | None = None,
    ):
        from faster_whisper import WhisperModel

        defaults = SpeechSettings() if use_repetition_guard else None
        self.name = name
        self.task = task
        self.model_seconds = 0.0
        self._language = language
        self._rate = sampling_rate
        self._max_tokens_per_second = (
            defaults.asr_max_tokens_per_second if (defaults and max_tokens_per_second is None) else max_tokens_per_second
        )
        self._min_max_tokens = (
            defaults.asr_min_max_tokens if (defaults and min_max_tokens is None) else min_max_tokens
        )
        self._max_word_repeats = (
            defaults.asr_max_word_repeats if (defaults and max_word_repeats is None) else max_word_repeats
        )
        self._model = WhisperModel(model_dir, device=device, compute_type=compute_type)

    def predict(self, sample_path: Path) -> str:
        audio = load_mono(sample_path, self._rate)
        kwargs: dict = {"language": self._language, "task": TRANSCRIBE}
        if self._max_tokens_per_second is not None and self._min_max_tokens is not None:
            kwargs["max_new_tokens"] = token_limit_for_audio(
                len(audio),
                self._rate,
                self._max_tokens_per_second,
                self._min_max_tokens,
            )
        started = time.perf_counter()
        segments, _ = self._model.transcribe(audio, **kwargs)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        if self._max_word_repeats is not None:
            text = trim_word_repeats(text, self._max_word_repeats)
        self.model_seconds = time.perf_counter() - started
        return text
