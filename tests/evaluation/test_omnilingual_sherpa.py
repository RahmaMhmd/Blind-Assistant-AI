import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from src.evaluation.adapters.omnilingual_sherpa import OmnilingualSherpaAdapter
from src.evaluation.registry import ADAPTERS


def test_omnilingual_adapter_registered():
    assert ADAPTERS["omnilingual_sherpa"] is OmnilingualSherpaAdapter


def test_omnilingual_adapter_predict(tmp_path, monkeypatch):
    seen = {}

    class FakeStream:
        def __init__(self):
            self.result = SimpleNamespace(text="  اهلا  ")

        def accept_waveform(self, rate, audio):
            seen["rate"] = rate
            seen["samples"] = len(audio)

    class FakeRecognizer:
        @classmethod
        def from_omnilingual_asr_ctc(cls, **kwargs):
            seen["kwargs"] = kwargs
            return cls()

        def create_stream(self):
            return FakeStream()

        def decode_stream(self, stream):
            seen["decoded"] = True

    fake_module = types.ModuleType("sherpa_onnx")
    fake_module.OfflineRecognizer = FakeRecognizer
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_module)

    wav_path = tmp_path / "sample.wav"
    sf.write(wav_path, np.zeros(1600, dtype=np.float32), 16000)

    adapter = OmnilingualSherpaAdapter(
        name="omnilingual-v1-cpu",
        task="speech_recognition",
        model_path="model.onnx",
        tokens_path="tokens.txt",
        sampling_rate=16000,
        num_threads=2,
    )
    text = adapter.predict(Path(wav_path))

    assert text == "اهلا"
    assert seen["decoded"] is True
    assert seen["rate"] == 16000
    assert seen["samples"] == 1600
    assert seen["kwargs"]["num_threads"] == 2
    assert adapter.model_seconds >= 0.0
