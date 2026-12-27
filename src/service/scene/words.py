"""egyptian words for the english names that the model uses"""

import json
from functools import cached_property
from pathlib import Path


class SceneWords:
    def __init__(self, path: Path):
        self._all = json.loads(path.read_text(encoding="utf-8"))

    @cached_property
    def places(self) -> list[str]:
        return list(self._all["places"])

    @cached_property
    def dangers(self) -> list[str]:
        return list(self._all["second_look"])

    def place(self, name: str) -> str:
        return self._all["places"][name]

    def known(self, name: str) -> str | None:
        """our own name for the thing or none when we have no word for it"""
        things, aliases = self._all["things"], self._all["aliases"]
        clean = " ".join(name.lower().split())

        for tried in (clean, clean.removesuffix("s")):
            tried = aliases.get(tried, tried)
            if tried in things:
                return tried

        # owl candle holder is still a candle
        for word in reversed(clean.split()):
            if word in self._all["inside"]:
                return word

        return None

    def thing(self, name: str) -> str:
        return self._all["things"][name]

    def family(self, name: str) -> str | None:
        """knife and knives are the same danger"""
        known = self.known(name)

        return self._all["same"].get(known, known)

    def is_underfoot(self, name: str) -> bool:
        return name in self._all["underfoot"]

    def is_danger(self, name: str) -> bool:
        return name in self._all["danger"]
