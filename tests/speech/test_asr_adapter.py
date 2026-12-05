import sys
import types


from src.evaluation.adapters.whisper_fast import FasterWhisperAdapter
from src.evaluation.registry import ADAPTERS
from tests.speech.support import encode, tone

LANGUAGE = "ar"
SAMPLE_RATE = 16000
SEGMENT_TEXTS = [" first ", "second "]


class FakeModel:
    calls = []

    def __init__(self, path, device, compute_type):
        self.settings = (path, device, compute_type)

    def transcribe(self, audio, language, task):
        FakeModel.calls.append((len(audio), language, task))
        return [types.SimpleNamespace(text=text) for text in SEGMENT_TEXTS], None


def build(monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    return FasterWhisperAdapter("m", "speech_recognition", "dir", LANGUAGE, SAMPLE_RATE, "cpu", "int8")


def test_adapter_is_registered():
    assert ADAPTERS["faster_whisper"] is FasterWhisperAdapter


def test_segments_are_joined_and_language_is_passed(monkeypatch, tmp_path):
    clip = tmp_path / "clip.wav"
    clip.write_bytes(encode(tone(1)))
    adapter = build(monkeypatch)

    assert adapter.predict(clip) == "first second"
    assert FakeModel.calls[-1] == (SAMPLE_RATE, LANGUAGE, "transcribe")


def test_model_seconds_is_recorded_per_call(monkeypatch, tmp_path):
    clip = tmp_path / "clip.wav"
    clip.write_bytes(encode(tone(1)))
    adapter = build(monkeypatch)
    adapter.predict(clip)

    assert adapter.model_seconds >= 0.0
    assert isinstance(adapter.model_seconds, float)


def test_config_entries_use_registered_adapters():
    from src.evaluation.config import load_config

    models = load_config()["models"]
    fast = [spec for spec in models.values() if spec["adapter"] == "faster_whisper"]

    assert len(fast) == 6 and all(spec["task"] == "speech_recognition" for spec in fast)
