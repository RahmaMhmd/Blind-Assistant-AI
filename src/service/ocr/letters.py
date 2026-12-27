"""a small reader on the cpu that checks the letters and numbers of the big model"""

import csv
import io
import logging
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from statistics import mean

from .numbers import numbers
from .page import clean_page
from .settings import OcrModelSettings

logger = logging.getLogger(__name__)
# 3 finds the parts of the page alone and 6 takes it as one part
PAGE_MODES = (3, 6)
WORD_LEVEL = "5"


@dataclass(frozen=True)
class SmallRead:
    text: str = ""
    confidence: float = 0.0
    numbers: frozenset[str] = frozenset()


class LetterReader:
    """any failure gives an empty read so the page is still read by the big model"""

    def __init__(self, settings: OcrModelSettings):
        self._cfg = settings

    def read(self, image: bytes) -> SmallRead:
        if not self._cfg.letters_command:
            return SmallRead()

        try:
            page = clean_page(image)
            with ThreadPoolExecutor(len(PAGE_MODES)) as pool:
                reads = list(pool.map(lambda mode: self._run(page, mode), PAGE_MODES))
        except Exception as problem:
            logger.warning("small reader failed with %s", type(problem).__name__)
            return SmallRead()

        best = max(reads, key=lambda read: read.confidence)
        seen = frozenset().union(*(read.numbers for read in reads))
        clear = best.confidence >= self._cfg.letters_min_confidence

        return SmallRead(best.text if clear else "", best.confidence, seen)

    def _run(self, page: bytes, mode: int) -> SmallRead:
        cfg = self._cfg
        data = ["--tessdata-dir", cfg.letters_data] if cfg.letters_data else []
        command = [cfg.letters_command, "-", "-", *data, "-l", cfg.letters_languages]
        command += ["--psm", str(mode), "--dpi", "200", "-c", "tessedit_create_tsv=1"]
        done = subprocess.run(
            command,
            input=page,
            capture_output=True,
            timeout=cfg.letters_timeout_seconds,
            check=True,
        )

        return _parse(done.stdout.decode("utf-8", "replace"))


def _parse(table: str) -> SmallRead:
    lines, scores = {}, []

    for row in csv.DictReader(io.StringIO(table), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["level"] == WORD_LEVEL and row["text"].strip():
            place = (row["block_num"], row["par_num"], row["line_num"])
            lines.setdefault(place, []).append(row["text"])
            scores.append(float(row["conf"]))

    text = "\n".join(" ".join(words) for words in lines.values())

    return SmallRead(text, mean(scores) if scores else 0.0, frozenset(numbers(text)))
