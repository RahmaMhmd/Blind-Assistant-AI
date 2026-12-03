from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str
    confidence: float | None


class AsrEngine(Protocol):
    name: str
    version: str

    def transcribe(self, audio: np.ndarray, language: str | None) -> Transcript: ...
