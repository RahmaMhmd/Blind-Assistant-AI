import csv

from src.evaluation.normalization import get_normalizer
from src.service.speech.postprocess import load_post_processor
from tests.speech.support import SMOKE

LEXICON = SMOKE / "lexicon_smoke.csv"


def first_pair():
    with LEXICON.open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    return row["variant"], row["canonical"]


def test_variant_spelling_becomes_the_command_spelling():
    variant, canonical = first_pair()
    post = load_post_processor(LEXICON, get_normalizer())

    assert post(f"x {variant}") == get_normalizer()(f"x {canonical}")


def test_without_a_lexicon_only_normalization_happens():
    post = load_post_processor(None, get_normalizer())

    assert post("Hello,  World") == "hello world"


def test_a_variant_inside_a_longer_word_is_left_alone():
    variant, _ = first_pair()
    post = load_post_processor(LEXICON, get_normalizer())

    assert post(f"{variant}x") == get_normalizer()(f"{variant}x")
