from pydantic import Field, ValidationError, field_validator

from src.contracts import ErrorCode
from src.contracts.models import StrictModel
from src.contracts.results import SceneStatus

from ..errors.exceptions import ModelServiceError

SCHEMA_NAME = "scene_reply"


class SceneReply(StrictModel):
    """the only json shape the model may send back"""

    status: SceneStatus
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("blank text")

        return value.strip()


def response_format() -> dict:
    """same plain schema shape the router uses with this model"""
    schema = {
        "type": "object",
        "properties": {
            "status": {"enum": [status.value for status in SceneStatus]},
            "text": {"type": "string"},
        },
        "required": ["status", "text"],
        "additionalProperties": False,
    }

    return {
        "type": "json_schema",
        "json_schema": {"name": SCHEMA_NAME, "schema": schema},
    }


def read_reply(content: object, model_name: str) -> SceneReply:
    try:
        return SceneReply.model_validate_json(content)
    except (ValidationError, TypeError):
        raise ModelServiceError(
            ErrorCode.INTERNAL_SERVER_ERROR,
            model_name=model_name,
        ) from None
