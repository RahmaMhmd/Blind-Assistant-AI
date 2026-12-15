"""turn one PaddleOCR-VL result into ordered heading and paragraph blocks"""

from dataclasses import dataclass

from .classify import RawBlock, classify

PARSING_KEY = "parsing_res_list"
SCORE_KEY = "layout_det_res"


@dataclass(frozen=True)
class PageBlock:
    blockType: str
    text: str


def page_blocks(parsing: list[dict]) -> list[PageBlock]:
    raw = [
        RawBlock(
            label=item.get("block_label", "text"),
            text=(item.get("block_content") or "").strip(),
            height=_height(item.get("block_bbox")),
        )
        for item in parsing
    ]
    raw = [block for block in raw if block.text]
    kinds = classify(raw)

    return [PageBlock(kind, block.text) for kind, block in zip(kinds, raw)]


def mean_layout_score(layout: dict) -> float:
    scores = [box["score"] for box in layout.get("boxes", [])]

    return sum(scores) / len(scores) if scores else 0.0


def _height(bbox) -> float:
    if not bbox or len(bbox) != 4:
        return 0.0

    return float(bbox[3] - bbox[1])