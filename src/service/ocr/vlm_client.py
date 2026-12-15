import base64
import json
import urllib.error
import urllib.request

from src.contracts import ErrorCode

from ..errors.exceptions import ModelServiceError


DEFAULT_MODEL = "PaddlePaddle/PaddleOCR-VL"
DEFAULT_TIMEOUT = 180
MODEL_NAME = "paddleocr-vl"


class VlmOcrClient:
    def __init__(
        self,
        base_url: str,
        model: str = DEFAULT_MODEL,
        timeout: int = DEFAULT_TIMEOUT,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def read(self, image: bytes) -> str:
        encoded = base64.b64encode(image).decode("ascii")

        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 2048,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{encoded}"
                            },
                        },
                        {
                            "type": "text",
                            "text": (
                                "Perform document OCR. Preserve the original "
                                "reading order. Return the recognized text "
                                "without adding explanations or summaries."
                            ),
                        },
                    ],
                }
            ],
        }

        request = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(
                request, timeout=self.timeout
            ) as response:
                result = json.loads(response.read())

            content = result["choices"][0]["message"]["content"]

        except TimeoutError:
            raise ModelServiceError(
                ErrorCode.REQUEST_TIMEOUT,
                model_name=MODEL_NAME,
            ) from None

        except urllib.error.URLError:
            raise ModelServiceError(
                ErrorCode.SERVICE_UNAVAILABLE,
                model_name=MODEL_NAME,
            ) from None

        except (json.JSONDecodeError, KeyError, IndexError, TypeError):
            raise ModelServiceError(
                ErrorCode.INTERNAL_SERVER_ERROR,
                model_name=MODEL_NAME,
            ) from None

        if not isinstance(content, str) or not content.strip():
            raise ModelServiceError(
                ErrorCode.NO_TEXT_DETECTED,
                model_name=MODEL_NAME,
            )

        return content.strip()