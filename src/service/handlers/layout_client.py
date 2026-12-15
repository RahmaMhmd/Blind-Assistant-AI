import json
import urllib.request

from src.contracts import ErrorCode

from ..errors.exceptions import ModelServiceError
from .ocr import OcrLine

LAYOUT_PATH = "/layout"
IMAGE_CONTENT_TYPE = "application/octet-stream"


class LayoutOcrEngine:
    """calls the ocr-layout service and returns its blocks as lines"""

    def __init__(self, base_url: str, timeout_seconds: float):
        self._url = base_url.rstrip("/") + LAYOUT_PATH
        self._timeout = timeout_seconds

    def read(self, image: bytes) -> list[OcrLine]:
        request = urllib.request.Request(
            self._url,
            data=image,
            headers={"Content-Type": IMAGE_CONTENT_TYPE},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as answer:
                body = json.loads(answer.read())
            confidence = float(body["confidence"])

            return [
                OcrLine(block["text"], confidence, block["blockType"])
                for block in body["blocks"]
            ]
        except (OSError, ValueError, KeyError, TypeError) as problem:
            raise ModelServiceError(ErrorCode.SERVICE_UNAVAILABLE) from problem