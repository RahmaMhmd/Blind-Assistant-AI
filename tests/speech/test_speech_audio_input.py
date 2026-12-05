import pytest

from src.contracts import ErrorCode
from src.service.errors.exceptions import ModelServiceError
from src.service.speech.audio_input import MAX_FRAMES, decode_audio
from src.service.speech.constants import AUDIO_SAMPLE_RATE, MAX_AUDIO_SECONDS
from tests.speech.support import encode, tone

LIMIT = 10_000_000
SHORT_SECONDS = 2
OTHER_RATE = 44100
TRUNCATED_BYTES = 100


def code_of(data: bytes, limit: int = LIMIT) -> ErrorCode:
    with pytest.raises(ModelServiceError) as caught:
        decode_audio(data, limit)
    return caught.value.error_code


def test_wav_decodes_to_float_samples():
    samples = decode_audio(encode(tone(SHORT_SECONDS)), LIMIT)

    assert samples.dtype == "float32"
    assert len(samples) == SHORT_SECONDS * AUDIO_SAMPLE_RATE


def test_ogg_opus_decodes():
    data = encode(tone(SHORT_SECONDS), fmt="OGG", subtype="OPUS")

    assert len(decode_audio(data, LIMIT)) == SHORT_SECONDS * AUDIO_SAMPLE_RATE


def test_exactly_the_maximum_length_is_accepted():
    assert len(decode_audio(encode(tone(MAX_AUDIO_SECONDS)), LIMIT)) == MAX_FRAMES


def test_longer_than_the_maximum_is_rejected():
    assert code_of(encode(tone(MAX_AUDIO_SECONDS + 1))) == ErrorCode.FILE_TOO_LARGE


def test_byte_limit_is_checked_before_decoding():
    assert code_of(encode(tone(SHORT_SECONDS)), limit=10) == ErrorCode.FILE_TOO_LARGE


def test_other_sample_rate_is_rejected():
    assert code_of(encode(tone(SHORT_SECONDS, OTHER_RATE), rate=OTHER_RATE)) == ErrorCode.BAD_REQUEST


def test_stereo_is_rejected():
    stereo = tone(SHORT_SECONDS).reshape(-1, 1).repeat(2, axis=1)

    assert code_of(encode(stereo)) == ErrorCode.BAD_REQUEST


def test_vorbis_is_rejected():
    assert code_of(encode(tone(SHORT_SECONDS), fmt="OGG", subtype="VORBIS")) == ErrorCode.BAD_REQUEST


@pytest.mark.parametrize("blob", [b"", b"not audio" * 50])
def test_garbage_is_rejected(blob):
    assert code_of(blob) == ErrorCode.BAD_REQUEST


def test_cut_off_upload_is_rejected():
    data = encode(tone(SHORT_SECONDS))[:TRUNCATED_BYTES]

    assert code_of(data) == ErrorCode.BAD_REQUEST
