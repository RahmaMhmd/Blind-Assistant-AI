import pytest

from src.service.ocr.mirror import right_way

SMALL = "عصير ليمون 30\nقرص واحد كل 8 ساعات بعد الأكل"


@pytest.mark.parametrize(
    ("line", "right"),
    [
        ("30 ريصع نوميل", "30 عصير ليمون"),
        ("لكألا دعب تاعاس 8 لك دحاو صرق", "قرص واحد كل 8 ساعات بعد الأكل"),
        ("30 عصير ليمون", "30 عصير ليمون"),
        ("كلام تاني خالص", "كلام تاني خالص"),
        ("Net 750 ml", "Net 750 ml"),
        ("314", "314"),
    ],
)
def test_a_backwards_line_is_turned(line, right):
    assert right_way(line, SMALL) == right


def test_a_word_that_can_not_start_this_way_is_turned_without_help():
    assert right_way("25 ةوهق", "") == "25 قهوة"
    assert right_way("25 قهوة", "") == "25 قهوة"


def test_the_service_says_the_right_way(vllm, post_ocr, small_reader):
    vllm.content = "30 ريصع نوميل"
    body = post_ocr(letters_command=small_reader("عصير ليمون 30"))

    assert body.json()["data"]["extractedText"] == "30 عصير ليمون"
