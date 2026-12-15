"""expected blocks come from real PaddleOCR-VL runs on Colab (T4)"""

from src.ocr_layout.classify import HEADING, PARAGRAPH, RawBlock, classify
from src.ocr_layout.extract import mean_layout_score, page_blocks

DOC_PAGE = [  # 600x337 page: one title and eight short words
    {"block_label": "text", "block_content": "أنواع الخط العربي", "block_bbox": [76, 43, 528, 131]},
    {"block_label": "text", "block_content": "ثلث", "block_bbox": [106, 163, 158, 191]},
    {"block_label": "text", "block_content": "نسخ", "block_bbox": [215, 163, 275, 198]},
    {"block_label": "text", "block_content": "رقعة", "block_bbox": [322, 161, 390, 193]},
    {"block_label": "text", "block_content": "كوفى", "block_bbox": [427, 146, 519, 199]},
    {"block_label": "text", "block_content": "1", "block_bbox": [163, 253, 212, 277]},
    {"block_label": "text", "block_content": "ديوانى", "block_bbox": [262, 246, 344, 279]},
    {"block_label": "text", "block_content": "فارسى", "block_bbox": [373, 234, 452, 277]},
]

POSTER_PAGE = [  # 1080x1080 poster: small header, big body, small footer
    {"block_label": "text", "block_content": "فقرات احتفال اليوم العالمي للغة العربية في\nالمدرسة: برنامج كامل",
     "block_bbox": [169, 103, 916, 226]},
    {"block_label": "text", "block_content": "الحصة الأولى (حصة\nنشاط) : مسابقة «من يعرف\nالمعنى؟“ بين الصفوف : كلمة\nغريبة ومعناها.",
     "block_bbox": [123, 277, 962, 800]},
    {"block_label": "text", "block_content": "kalimat1.com · کلمات وعبارات", "block_bbox": [336, 961, 747, 1001]},
]


def test_doc_title_is_heading_and_words_are_paragraphs():
    blocks = page_blocks(DOC_PAGE)

    assert blocks[0].blockType == HEADING
    assert blocks[0].text == "أنواع الخط العربي"
    assert [b.blockType for b in blocks[1:]] == [PARAGRAPH] * 7


def test_reading_order_is_kept():
    texts = [b.text for b in page_blocks(DOC_PAGE)]

    assert texts == [item["block_content"] for item in DOC_PAGE]


def test_poster_header_is_not_detected_as_heading_known_limitation():
    # poster titles look like body text to the layout model; the rule
    # only catches clearly bigger one or two line text
    blocks = page_blocks(POSTER_PAGE)

    assert [b.blockType for b in blocks] == [PARAGRAPH, PARAGRAPH, PARAGRAPH]


def test_title_label_is_always_heading():
    blocks = [RawBlock("doc_title", "عنوان", 20), RawBlock("text", "نص", 20)]

    assert classify(blocks) == [HEADING, PARAGRAPH]


def test_long_block_is_never_heading_even_if_tall():
    blocks = [RawBlock("text", "a\nb\nc\nd", 400), RawBlock("text", "x", 20), RawBlock("text", "y", 20)]

    assert classify(blocks)[0] == PARAGRAPH


def test_empty_blocks_are_dropped():
    parsing = DOC_PAGE + [{"block_label": "text", "block_content": "   ", "block_bbox": [0, 0, 10, 10]}]

    assert len(page_blocks(parsing)) == len(DOC_PAGE)


def test_mean_layout_score_handles_missing_boxes():
    assert mean_layout_score({}) == 0.0
    assert mean_layout_score({"boxes": [{"score": 0.5}, {"score": 0.7}]}) == 0.6