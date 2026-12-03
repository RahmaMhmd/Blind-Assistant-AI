import io

import numpy as np
import soundfile

from src.contracts import ErrorCode

from ..errors.exceptions import ModelServiceError
from .constants import (
    AUDIO_CHANNELS,
    AUDIO_SAMPLE_RATE,
    MAX_AUDIO_SECONDS,
    MIN_AUDIO_SECONDS,
    OGG_FORMAT,
    OPUS_SUBTYPE,
    WAV_FORMAT,
    WAV_SUBTYPES,
)

MAX_FRAMES = MAX_AUDIO_SECONDS * AUDIO_SAMPLE_RATE
MIN_FRAMES = int(MIN_AUDIO_SECONDS * AUDIO_SAMPLE_RATE)
ALLOWED = {WAV_FORMAT: WAV_SUBTYPES, OGG_FORMAT: frozenset({OPUS_SUBTYPE})}


def _reject(code: ErrorCode, reason: str) -> ModelServiceError:
    return ModelServiceError(code, details=[reason])


def _check_header(info) -> None:
    if info.subtype not in ALLOWED.get(info.format, frozenset()):
        raise _reject(ErrorCode.BAD_REQUEST, "audio must be wav or ogg opus")
    if info.samplerate != AUDIO_SAMPLE_RATE or info.channels != AUDIO_CHANNELS:
        raise _reject(ErrorCode.BAD_REQUEST, "audio must be 16 kHz mono")
    if info.frames < MIN_FRAMES:
        raise _reject(ErrorCode.BAD_REQUEST, "audio is empty or cut off")
    if info.frames > MAX_FRAMES:
        raise _reject(ErrorCode.FILE_TOO_LARGE, "audio is too long")


def decode_audio(data: bytes, max_bytes: int) -> np.ndarray:
    """decode in memory and never write the audio to disk"""
    if len(data) > max_bytes:
        raise _reject(ErrorCode.FILE_TOO_LARGE, "audio file is too large")

    try:
        _check_header(soundfile.info(io.BytesIO(data)))
        samples, _ = soundfile.read(io.BytesIO(data), frames=MAX_FRAMES + 1, dtype="float32")
    except soundfile.LibsndfileError:
        raise _reject(ErrorCode.BAD_REQUEST, "audio could not be decoded") from None

    if len(samples) > MAX_FRAMES:
        raise _reject(ErrorCode.FILE_TOO_LARGE, "audio is too long")
    return samples
