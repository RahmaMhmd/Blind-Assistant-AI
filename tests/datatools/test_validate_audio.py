import numpy as np
import soundfile as sf

from tools.validate_audio import main, validate_wav


def _write_wav(path, sr=16000, channels=1, duration=1.0, amp=0.2):
    t = np.arange(int(sr * duration)) / sr
    sig = (amp * np.sin(2 * np.pi * 440 * t)).astype("float32")
    data = sig if channels == 1 else np.stack([sig, sig], axis=1)
    sf.write(str(path), data, sr)


def test_valid_mono_16khz_wav_passes(tmp_path):
    p = tmp_path / "ok.wav"
    _write_wav(p)
    res = validate_wav(p)
    assert res.ok and res.issues == []
    assert main([str(p)]) == 0


def test_rejects_stereo_wrong_sr_clipped_and_silent(tmp_path):
    bad_sr = tmp_path / "sr.wav"
    _write_wav(bad_sr, sr=8000)
    assert any("sample_rate=8000" in i for i in validate_wav(bad_sr).issues)

    stereo = tmp_path / "st.wav"
    _write_wav(stereo, channels=2)
    assert any("channels=2" in i for i in validate_wav(stereo).issues)

    silent = tmp_path / "sil.wav"
    _write_wav(silent, amp=0.0)
    assert any("silence_rms" in i for i in validate_wav(silent).issues)

    clipped = tmp_path / "clip.wav"
    _write_wav(clipped, amp=1.0)
    assert any("clipping_ratio" in i for i in validate_wav(clipped).issues)

    assert main([str(tmp_path)]) == 1
