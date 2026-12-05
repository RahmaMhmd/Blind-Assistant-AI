import time
from pathlib import Path

from .audio import load_mono


class OmnilingualSherpaAdapter:
    def __init__(
        self,
        name: str,
        task: str,
        model_path: str,
        tokens_path: str,
        sampling_rate: int = 16000,
        num_threads: int = 2,
        decoding_method: str = "greedy_search",
        provider: str = "cpu",
    ):
        import sherpa_onnx

        self.name = name
        self.task = task
        self.model_seconds = 0.0
        self._rate = sampling_rate
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
            model=model_path,
            tokens=tokens_path,
            num_threads=num_threads,
            decoding_method=decoding_method,
            provider=provider,
        )

    def predict(self, sample_path: Path) -> str:
        audio = load_mono(sample_path, self._rate)
        started = time.perf_counter()
        stream = self._recognizer.create_stream()
        stream.accept_waveform(self._rate, audio)
        self._recognizer.decode_stream(stream)
        text = stream.result.text.strip()
        self.model_seconds = time.perf_counter() - started
        return text
