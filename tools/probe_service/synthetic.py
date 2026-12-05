import io
import struct
import wave

from src.service.speech.constants import AUDIO_CHANNELS, AUDIO_SAMPLE_RATE, MAX_AUDIO_SECONDS

SAMPLE_WIDTH = 2
EXTRA_SECONDS = 2
SILENT_SECONDS = 1
TOO_SHORT_SECONDS = 0.01
BROKEN_BYTES = b"this is not audio"


def silent_wav(seconds: float) -> bytes:
    frames = int(seconds * AUDIO_SAMPLE_RATE)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(AUDIO_CHANNELS)
        handle.setsampwidth(SAMPLE_WIDTH)
        handle.setframerate(AUDIO_SAMPLE_RATE)
        handle.writeframes(struct.pack("<h", 0) * frames)
    return buffer.getvalue()


def error_cases() -> dict[str, bytes]:
    return {
        "silent": silent_wav(SILENT_SECONDS),
        "too_long": silent_wav(MAX_AUDIO_SECONDS + EXTRA_SECONDS),
        "too_short": silent_wav(TOO_SHORT_SECONDS),
        "not_audio": BROKEN_BYTES,
    }
