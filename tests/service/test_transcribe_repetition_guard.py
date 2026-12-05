import sys
import types
from types import SimpleNamespace

import numpy as np

from src.service.speech.asr_service import AsrService
from src.service.speech.asr_types import Transcript
from src.service.speech.faster_whisper_engine import FasterWhisperEngine
from src.service.speech.repetition_guard import token_limit_for_audio, trim_word_repeats
from src.service.speech.serving_card import ServingCard


class _FakeEngine:
    name = "whisper-large-v3-turbo"
    version = "41f01f3fe87f"

    def __init__(self, text: str):
        self._text = text

    def transcribe(self, audio: np.ndarray, language: str | None) -> Transcript:
        return Transcript(self._text, language or "ar", None)


def test_cuts_mgb3_repetition_loop():
    loop_text = "وهو بردوان اي اي اي اي اي اي اي اي اي اي"
    service = AsrService(_FakeEngine(loop_text), postprocess=None, max_word_repeats=3)
    res = service.transcribe(np.zeros(16000, dtype=np.float32), "ar-EG")
    assert res.transcript == "وهو بردوان اي اي اي"


def test_keeps_normal_text_intact():
    normal = "أهلا بكم في برنامج حلو حادق معاك وسالي فؤاد"
    assert trim_word_repeats(normal, max_repeats=3) == normal


def test_token_limit_scales_with_audio_length():
    assert token_limit_for_audio(16000, 16000, 12.0, 32) == 32
    assert token_limit_for_audio(16000 * 7, 16000, 12.0, 32) == 84


def test_faster_whisper_passes_max_new_tokens(monkeypatch):
    seen = {}

    class FakeModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, audio, **kwargs):
            seen.update(kwargs)
            return [SimpleNamespace(text="وقف")], SimpleNamespace(language="ar")

    fake_mod = types.ModuleType("faster_whisper")
    fake_mod.WhisperModel = FakeModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_mod)

    card = ServingCard(name="whisper-large-v3-turbo", version="41f01f3fe87f")
    engine = FasterWhisperEngine("unused", card, "cpu", "int8", max_tokens_per_second=10.0, min_max_tokens=32)
    out = engine.transcribe(np.zeros(16000 * 5, dtype=np.float32), "ar")
    assert out.text == "وقف"
    assert seen["max_new_tokens"] == 50
