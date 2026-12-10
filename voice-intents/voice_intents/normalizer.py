from typing import NamedTuple

from .files import read_json, settings


class Normalized(NamedTuple):
    text: str
    has_latin: bool


def in_ranges(code, ranges):
    return any(low <= code <= high for low, high in ranges)


def collapse_repeats(text, limit):
    kept = []
    run = 0
    for char in text:
        run = run + 1 if kept and kept[-1] == char else 1
        if run <= limit:
            kept.append(char)
    return "".join(kept)


class Normalizer:
    def __init__(self, rules):
        self.rules = rules
        self.char_map = dict(rules["map"])
        for start in rules["digit_starts"]:
            self.char_map.update({chr(start + digit): str(digit) for digit in range(10)})

    @classmethod
    def from_settings(cls):
        return cls(read_json(settings()["paths"]["normalizer"]))

    def __call__(self, raw):
        rules = self.rules
        kept = []
        has_latin = False
        for char in raw:
            code = ord(char)
            if in_ranges(code, rules["latin_ranges"]):
                has_latin = True
                kept.append(" ")
            elif in_ranges(code, rules["drop_ranges"]):
                continue
            elif in_ranges(code, rules["separator_ranges"]):
                kept.append(" ")
            else:
                kept.append(self.char_map.get(char, char))
        text = collapse_repeats("".join(kept), rules["max_repeat"])
        return Normalized(" ".join(text.split()), has_latin)
