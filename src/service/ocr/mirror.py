"""the big model sometimes writes an arabic line letter by letter from the wrong end"""

import re
from difflib import SequenceMatcher

ARABIC_WORD = re.compile("[\u0621-\u064a]+")
# this letter only comes at the end of a word
NEVER_FIRST = "ة"
ALIKE = 0.6
BETTER_BY = 0.2


def _letters(line: str) -> str:
    return " ".join(ARABIC_WORD.findall(line))


def _alike(one: str, other: str) -> float:
    return SequenceMatcher(None, one, other, autojunk=False).ratio()


def _turn_words(line: str) -> str:
    return ARABIC_WORD.sub(lambda found: found.group()[::-1], line)


def _turn_order(line: str) -> str:
    """the words from the last to the first and every number stays in its place"""
    words = line.split()
    places = [place for place, word in enumerate(words) if ARABIC_WORD.search(word)]

    for place, word in zip(places, [words[place] for place in reversed(places)]):
        words[place] = word

    return " ".join(words)


def right_way(line: str, small_text: str) -> str:
    """the line itself or its right way when the small reader saw it the other way"""
    letters = _letters(line)
    if not letters:
        return line

    seen = [_letters(other) for other in small_text.splitlines()]

    def score(text: str) -> float:
        return max((_alike(_letters(text), other) for other in seen), default=0.0)

    turned = _turn_words(line)
    best = max((turned, _turn_order(turned)), key=score)
    backwards = any(word.startswith(NEVER_FIRST) for word in letters.split())

    if backwards or score(best) >= max(ALIKE, score(line) + BETTER_BY):
        return best

    return line
