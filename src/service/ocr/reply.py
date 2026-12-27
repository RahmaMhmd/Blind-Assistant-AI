"""turns the plain words of the model into blocks"""

from src.contracts.results import OcrBlock

HEADING_MARK = "#"
HEADING, PARAGRAPH = "heading", "paragraph"
NOTHING = "NO TEXT"
MAX_REPEATS = 2


def read_blocks(content: str) -> list[OcrBlock]:
    """a line that starts with the mark is a heading and any other is a paragraph"""
    lines = [line.strip() for line in content.splitlines() if line.strip()]

    if lines == [NOTHING]:
        return []

    blocks, repeats = [], 0

    for number, line in enumerate(lines):
        repeats = repeats + 1 if number and line == lines[number - 1] else 0
        words = line.lstrip(HEADING_MARK + " ")
        if words and repeats < MAX_REPEATS:
            kind = HEADING if line.startswith(HEADING_MARK) else PARAGRAPH
            blocks.append(OcrBlock(blockType=kind, text=words))

    return blocks
