import shutil
from pathlib import Path

import pytest

from src.service.ocr.letters import LetterReader
from src.service.ocr.numbers import numbers
from src.service.ocr.settings import OcrModelSettings
from tests.scene.conftest import jpeg


def first_words(response) -> str:
    return response.json()["data"]["blocks"][0]["text"]


def test_the_small_read_is_a_hint_for_the_big_model(vllm, post_ocr, small_reader):
    vllm.content = "لبن 42.00"
    body = post_ocr(letters_command=small_reader("لبن 42.00", "<b>"))
    prompt = vllm.request["messages"][0]["content"]

    assert first_words(body) == "لبن 42.00"
    assert "لبن 42.00" in prompt and "<b>" not in prompt


@pytest.mark.parametrize(
    ("read", "small", "warned"),
    [
        ("الموعد ٣:٣٠", "الموعد 6:30", "3:30"),
        ("لبن 00.42", "لبن 42.00", "00.42"),
        ("باب 7", "باب", "7"),
        ("1 2 3 4", "باب", "أرقام كتير"),
    ],
)
def test_a_number_that_one_reader_saw_is_not_sure(vllm, post_ocr, small_reader, read, small, warned):
    vllm.content = read
    words = first_words(post_ocr(letters_command=small_reader(small)))

    assert words.startswith("خلي بالك") and warned in words


def test_the_same_number_in_arabic_digits_is_sure(vllm, post_ocr, small_reader):
    vllm.content = "رقم ١٧"

    assert first_words(post_ocr(letters_command=small_reader("رقم 17"))) == "رقم ١٧"


@pytest.mark.parametrize("command", ["", "/no/such/program"])
def test_the_page_is_read_without_the_small_reader(vllm, post_ocr, command):
    vllm.content = "باب"

    assert first_words(post_ocr(letters_command=command)) == "باب"
    assert "<text>" not in vllm.request["messages"][0]["content"]


def test_a_broken_small_reader_is_the_same_as_none(vllm, post_ocr, small_reader):
    vllm.content = "باب"

    assert first_words(post_ocr(letters_command=small_reader("x", broken=True))) == "باب"


def test_an_unclear_small_read_is_not_a_hint(vllm, post_ocr, small_reader):
    vllm.content = "باب"
    post_ocr(letters_command=small_reader("ضجيج", confidence=20))

    assert "ضجيج" not in vllm.request["messages"][0]["content"]


def test_numbers_keep_dates_and_times_together():
    assert numbers("يوم 18/01/2027 الساعة ٦:٣٠ و 312.50.") == ["18/01/2027", "6:30", "312.50"]


@pytest.mark.skipif(not shutil.which("tesseract"), reason="needs the program")
def test_the_real_program_answers_for_a_blank_photo():
    read = LetterReader(OcrModelSettings(_env_file=None, letters_languages="eng")).read(jpeg(300, 200))

    assert (read.text, read.numbers) == ("", frozenset())


def test_both_prompts_have_their_hash():
    for path in (OcrModelSettings().prompt_path, OcrModelSettings().hint_path):
        assert Path(path).with_suffix(".sha256").exists()
