"""pick heading or paragraph for each layout block"""

from dataclasses import dataclass
from statistics import median

HEADING = "heading"
PARAGRAPH = "paragraph"
TITLE_LABELS = frozenset({"doc_title", "paragraph_title"})
TEXT_LABEL = "text"
HEADING_HEIGHT_RATIO = 2.0
HEADING_MAX_LINES = 2


@dataclass(frozen=True)
class RawBlock:
    label: str
    text: str
    height: float

    @property
    def lines(self) -> int:
        return self.text.count("\n") + 1


def classify(blocks: list[RawBlock]) -> list[str]:
    """title labels always win; plain text is a heading only when its
    line height is clearly bigger than the page's typical line height"""
    if not blocks:
        return []

    typical = median(block.height / block.lines for block in blocks)

    return [_kind(block, typical) for block in blocks]


def _kind(block: RawBlock, typical: float) -> str:
    if block.label in TITLE_LABELS:
        return HEADING

    if block.label != TEXT_LABEL or block.lines > HEADING_MAX_LINES:
        return PARAGRAPH

    line_height = block.height / block.lines
    if line_height >= HEADING_HEIGHT_RATIO * typical:
        return HEADING

    return PARAGRAPH