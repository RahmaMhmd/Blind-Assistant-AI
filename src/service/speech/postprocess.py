from collections.abc import Callable
from pathlib import Path

from .rule_tables import padded, read_rows

VARIANT_COLUMN = "variant"
CANONICAL_COLUMN = "canonical"


class TextPostProcessor:
    """normalize then map dialect spellings to the command spelling"""

    def __init__(self, normalize: Callable[[str], str], pairs: list[tuple[str, str]]):
        self._normalize = normalize
        self._pairs = [(padded(normalize(v)), padded(normalize(c))) for v, c in pairs if normalize(v)]

    def __call__(self, text: str) -> str:
        result = padded(self._normalize(text))
        for variant, canonical in self._pairs:
            result = result.replace(variant, canonical)
        return result.strip()


def load_post_processor(path: str | Path | None, normalize) -> TextPostProcessor:
    pairs = []
    if path:
        rows = read_rows(path, (VARIANT_COLUMN, CANONICAL_COLUMN))
        pairs = [(r[VARIANT_COLUMN], r[CANONICAL_COLUMN]) for r in rows]
    return TextPostProcessor(normalize, pairs)
