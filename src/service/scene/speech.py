"""turns what the model saw into the words that the person hears"""

from src.contracts.results import SceneStatus

from .reply import SceneReply, SeenThing
from .words import SceneWords

FULL_SIZE = 1000
LEFT_END = FULL_SIZE * 0.36
RIGHT_START = FULL_SIZE * 0.64
NEAR_FROM = FULL_SIZE * 0.45
FEET_FROM = FULL_SIZE * 0.9
MIDDLE = FULL_SIZE // 2

FRONT, RIGHT, LEFT = "قدامك", "على يمينك", "على شمالك"
SIDES = (FRONT, RIGHT, LEFT)
WARNING = "خلي بالك،"
AND = " و"
BETWEEN = "، و"
THIS_HE, THIS_SHE = "ده", "دي"
SHE_WORDS = ("سكة", "أرض")
FEMININE_END = "ة"
NOT_SURE = "مش متأكد ده مكان إيه."
SOMETHING = "حاجة مش عارفها"
TAKE_AGAIN = {
    "dark": "الصورة ضلمة ومش باين فيها حاجة. صورها تاني في نور.",
    "blurry": "الصورة مهزوزة ومش واضحة. ثبت الموبايل وصورها تاني.",
    "cut": "الصورة مش جايبة المكان كله. ابعد شوية وصورها تاني.",
}


def side_of(x: int) -> str:
    """the side comes from a number because the model mixes up the words"""
    if x < LEFT_END:
        return LEFT

    return RIGHT if x >= RIGHT_START else FRONT


def _by_side(things: list[tuple[str, int]]) -> str:
    found = {side: [] for side in SIDES}

    for word, x in things:
        if word not in found[side_of(x)]:
            found[side_of(x)].append(word)

    return BETWEEN.join(f"{side} {AND.join(words)}" for side, words in found.items() if words)


def _place(word: str) -> str:
    first = word.split()[0]
    she = first.endswith(FEMININE_END) or first in SHE_WORDS

    return f"{THIS_SHE if she else THIS_HE} {word}."


class SceneSpeech:
    def __init__(self, words: SceneWords):
        self._words = words

    def _split(self, reply: SceneReply) -> tuple[list, list]:
        """a dangerous thing that is near the person is always a warning"""
        hazards = [self._at_feet(self._words.known(x.name), x) for x in reply.hazards]
        things = []

        for thing in reply.things:
            name = self._words.known(thing.name)
            near = thing.y >= NEAR_FROM and name and self._words.is_danger(name)
            (hazards if near else things).append(self._at_feet(name, thing))

        return hazards, things

    def _at_feet(self, name: str | None, thing: SeenThing) -> tuple:
        """stairs at the bottom of the photo are right in front of the person"""
        if name and self._words.is_underfoot(name) and thing.y >= FEET_FROM:
            thing = thing.model_copy(update={"x": MIDDLE})

        return name, thing

    def _word(self, name: str | None, unknown: str = "") -> str:
        return self._words.thing(name) if name else unknown

    def names(self, reply: SceneReply) -> list[str]:
        """the same words for the list on the screen"""
        hazards, things = self._split(reply)
        words = [self._word(name) for name, _ in [*hazards, *things]]

        return list(dict.fromkeys(word for word in words if word))

    def say(self, reply: SceneReply) -> str:
        if reply.status in TAKE_AGAIN:
            return TAKE_AGAIN[reply.status]

        hazards, things = self._split(reply)
        warned = {(self._word(name), side_of(x.x)) for name, x in hazards}
        danger = _by_side([(self._word(name, SOMETHING), x.x) for name, x in hazards])
        rest = _by_side(
            [
                (word, x.x)
                for name, x in things
                if (word := self._word(name)) and (word, side_of(x.x)) not in warned
            ]
        )
        unsure = reply.public_status is SceneStatus.NOT_SURE
        where = self._words.place(reply.place)
        known_place = "" if where in {word for word, _ in warned} else _place(where)
        place = NOT_SURE if unsure else known_place
        parts = [f"{WARNING} {danger}." if danger else "", place, f"{rest}." if rest else ""]

        return " ".join(part for part in parts if part)
