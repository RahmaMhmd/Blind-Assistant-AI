import csv
import io
from pathlib import Path

import numpy as np
import soundfile

from src.service.speech.constants import AUDIO_SAMPLE_RATE
from src.service.speech.settings import SpeechSettings

SMOKE = Path(__file__).resolve().parents[2] / "phase3/b/dev_smoke"
TONE_HZ = 440
TONE_LEVEL = 0.3


def smoke_settings(**overrides) -> SpeechSettings:
    base = {
        "command_list_path": str(SMOKE / "command_list_smoke.csv"),
        "intent_rules_path": str(SMOKE / "intent_rules_smoke.csv"),
        "slot_rules_path": str(SMOKE / "slot_rules_smoke.csv"),
    }
    return SpeechSettings(**{**base, **overrides})


def smoke_cases() -> list[dict]:
    with (SMOKE / "smoke_cases.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def tone(seconds: float, rate: int = AUDIO_SAMPLE_RATE) -> np.ndarray:
    steps = np.arange(int(seconds * rate)) / rate
    return (TONE_LEVEL * np.sin(2 * np.pi * TONE_HZ * steps)).astype("float32")


def encode(samples, rate=AUDIO_SAMPLE_RATE, fmt="WAV", subtype="PCM_16") -> bytes:
    buffer = io.BytesIO()
    soundfile.write(buffer, samples, rate, format=fmt, subtype=subtype)
    return buffer.getvalue()
