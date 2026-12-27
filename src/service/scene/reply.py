from typing import Annotated, Literal

from pydantic import BeforeValidator, StringConstraints, TypeAdapter, ValidationError

from src.contracts import ErrorCode
from src.contracts.models import StrictModel
from src.contracts.results import SceneStatus

from ..errors.exceptions import ModelServiceError

MAX_HAZARDS = 2
MAX_THINGS = 3
MAX_DANGERS = 3
BAD_PHOTO = ("dark", "blurry", "cut")
STATUSES = ("ok", "not_sure", *BAD_PHOTO)

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class SeenThing(StrictModel):
    name: Name
    x: int
    y: int


def _from_list(seen: object) -> object:
    """the model sends a short list because every extra word takes time"""
    if isinstance(seen, list) and len(seen) == len(SeenThing.model_fields):
        return dict(zip(SeenThing.model_fields, seen))

    return seen


def _is_name(text: object) -> bool:
    return isinstance(text, str) and any(letter.isalpha() for letter in text)


def _with_names(seen: object) -> object:
    """one thing without a name must not lose the whole answer"""
    if not isinstance(seen, list):
        return seen

    return [x for x in seen if not (isinstance(x, list) and x and not _is_name(x[0]))]


Seen = Annotated[SeenThing, BeforeValidator(_from_list)]
SeenList = Annotated[list[Seen], BeforeValidator(_with_names)]


DANGERS = TypeAdapter(SeenList)


class SceneReply(StrictModel):
    """the only json shape the model may send back"""

    status: Literal["ok", "not_sure", "dark", "blurry", "cut"]
    place: Name
    hazards: SeenList
    things: SeenList

    @property
    def public_status(self) -> SceneStatus:
        if self.status in BAD_PHOTO:
            return SceneStatus.BAD_PHOTO

        return SceneStatus(self.status)


def read_reply(content: object, places: list[str], model_name: str) -> SceneReply:
    try:
        reply = SceneReply.model_validate_json(content)
        if reply.place not in places:
            raise ValueError("unknown place")

        return reply
    except (ValidationError, ValueError, TypeError):
        raise ModelServiceError(
            ErrorCode.INTERNAL_SERVER_ERROR,
            model_name=model_name,
        ) from None


def read_dangers(content: object) -> list[SeenThing]:
    """a broken second look adds nothing and never loses the first answer"""
    try:
        return DANGERS.validate_json(content)
    except (ValidationError, TypeError):
        return []
