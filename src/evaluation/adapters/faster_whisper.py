from pathlib import Path


class FasterWhisperAdapter:
    """Run Whisper via CTranslate2 / faster-whisper on one audio file."""

    def __init__(
        self,
        name: str,
        task: str,
        model_id: str,
        language: str = "ar",
        compute_type: str = "int8",
        device: str = "auto",
        beam_size: int = 5,
    ):
        from faster_whisper import WhisperModel

        self.name = name
        self.task = task
        self._language = language
        self._beam_size = int(beam_size)
        self._model = WhisperModel(model_id, device=device, compute_type=compute_type)

    def predict(self, sample_path: Path) -> str:
        segments, _ = self._model.transcribe(
            str(sample_path),
            language=self._language,
            beam_size=self._beam_size,
        )
        return " ".join(seg.text.strip() for seg in segments).strip()
