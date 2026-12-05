from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

EXPECTED_SAMPLE_RATE = 16000
EXPECTED_CHANNELS = 1
MIN_DURATION_SEC = 0.3
MAX_DURATION_SEC = 10.0
CLIPPING_PEAK_THRESHOLD = 0.999
MAX_CLIPPED_RATIO = 0.01
MIN_RMS_SILENCE = 0.003


@dataclass(frozen=True)
class AudioCheckResult:
    path: Path
    ok: bool
    issues: list[str]
    sample_rate: int | None = None
    channels: int | None = None
    duration_s: float | None = None
    peak: float | None = None
    rms: float | None = None


def validate_wav(
    path: Path,
    *,
    expected_sr: int = EXPECTED_SAMPLE_RATE,
    expected_channels: int = EXPECTED_CHANNELS,
    min_duration_s: float = MIN_DURATION_SEC,
    max_duration_s: float = MAX_DURATION_SEC,
    clip_peak: float = CLIPPING_PEAK_THRESHOLD,
    max_clip_ratio: float = MAX_CLIPPED_RATIO,
    min_rms: float = MIN_RMS_SILENCE,
) -> AudioCheckResult:
    issues: list[str] = []
    if not path.is_file():
        return AudioCheckResult(path, False, ["file_not_found"])
    if path.suffix.lower() != ".wav":
        return AudioCheckResult(path, False, [f"unsupported_extension:{path.suffix}"])

    try:
        info = sf.info(str(path))
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as exc:
        return AudioCheckResult(path, False, [f"unreadable_audio:{exc}"])

    channels = int(info.channels)
    duration = float(len(data)) / float(sr) if sr > 0 else 0.0
    mono = data[:, 0] if channels == 1 else data.mean(axis=1)
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    rms = float(np.sqrt(np.mean(mono**2))) if mono.size else 0.0
    clipped_ratio = float(np.mean(np.abs(mono) >= clip_peak)) if mono.size else 0.0

    if sr != expected_sr:
        issues.append(f"sample_rate={sr} (expected {expected_sr})")
    if channels != expected_channels:
        issues.append(f"channels={channels} (expected {expected_channels})")
    if duration < min_duration_s:
        issues.append(f"too_short={duration:.2f}s (min {min_duration_s:.2f}s)")
    if duration > max_duration_s:
        issues.append(f"too_long={duration:.2f}s (max {max_duration_s:.2f}s)")
    if clipped_ratio > max_clip_ratio:
        issues.append(f"clipping_ratio={clipped_ratio:.4f} (max {max_clip_ratio})")
    if rms < min_rms:
        issues.append(f"silence_rms={rms:.6f} (min {min_rms})")

    return AudioCheckResult(
        path=path,
        ok=not issues,
        issues=issues,
        sample_rate=sr,
        channels=channels,
        duration_s=round(duration, 3),
        peak=round(peak, 4),
        rms=round(rms, 6),
    )
