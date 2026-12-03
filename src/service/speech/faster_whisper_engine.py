import numpy as np

from .asr_types import Transcript
from .serving_card import ServingCard

TASK = "transcribe"


class FasterWhisperEngine:
    """confidence stays null because segment log probability is not calibrated"""

    def __init__(self, model_path: str, card: ServingCard, device: str, compute_type: str):
        from faster_whisper import WhisperModel

        self.name = card.name
        self.version = card.version
        self._model = WhisperModel(model_path, device=device, compute_type=compute_type)

    def transcribe(self, audio: np.ndarray, language: str | None) -> Transcript:
        segments, info = self._model.transcribe(audio, language=language, task=TASK)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        return Transcript(text, info.language, None)
