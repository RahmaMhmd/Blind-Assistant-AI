from typing import get_args

from pydantic import ValidationError, model_validator

from src.contracts import ErrorCode
from src.contracts.models import StrictModel
from src.contracts.results import OcrBlock, OcrBlockType

from ..errors.exceptions import ModelServiceError

SCHEMA_NAME = "ocr_reply"


class OcrReply(StrictModel):
    """the only json shape the model may send back"""

    text: str
    blocks: list[OcrBlock]

    @model_validator(mode="after")
    def _both_or_none(self):
        if bool(self.text.strip()) != any(b.text.strip() for b in self.blocks):
            raise ValueError("text and blocks do not agree")

        return self

    def same_words(self) -> bool:
        return self.text.split() == " ".join(b.text for b in self.blocks).split()


def response_format() -> dict:
    text = {"type": "string"}
    block = {
        "type": "object",
        "properties": {
            "blockType": {"enum": list(get_args(OcrBlockType))},
            "text": text,
        },
        "required": ["blockType", "text"],
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": {"text": text, "blocks": {"type": "array", "items": block}},
        "required": ["text", "blocks"],
        "additionalProperties": False,
    }

    return {
        "type": "json_schema",
        "json_schema": {"name": SCHEMA_NAME, "schema": schema},
    }


def read_reply(content: object, model_name: str) -> OcrReply:
    try:
        return OcrReply.model_validate_json(content)
    except (ValidationError, TypeError):
        raise ModelServiceError(
            ErrorCode.INTERNAL_SERVER_ERROR,
            model_name=model_name,
        ) from None
