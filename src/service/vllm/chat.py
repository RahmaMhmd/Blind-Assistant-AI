"""the one client for the shared vllm server used by scene and ocr"""

import base64
import http.client
import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from src.contracts import ErrorCode

from ..errors.exceptions import ModelServiceError

CHAT_PATH = "/v1/chat/completions"
JSON_HEADERS = {"Content-Type": "application/json"}
NO_THINKING = {"enable_thinking": False}
# the server says length when the answer reached max tokens
CUT = "length"


@dataclass(frozen=True)
class ChatRequest:
    model: str
    prompt: str
    image: bytes
    max_tokens: int
    temperature: float
    response_format: dict | None = None
    grammar: str | None = None

    def payload(self) -> dict:
        encoded = base64.b64encode(self.image).decode("ascii")
        photo = {"url": f"data:image/jpeg;base64,{encoded}"}

        shape = {}
        if self.response_format:
            shape["response_format"] = self.response_format
        if self.grammar:
            shape["structured_outputs"] = {"grammar": self.grammar}

        return {
            **shape,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": NO_THINKING,
            "messages": [
                {"role": "system", "content": self.prompt},
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": photo}],
                },
            ],
        }


@dataclass(frozen=True)
class ChatAnswer:
    """model is the name the server says it answered with"""

    model: str | None
    content: object
    complete: bool = True


class VllmChat:
    """sends one photo with a prompt and turns every failure into our error"""

    def __init__(self, base_url: str, timeout_seconds: float, model_name: str):
        self._url = base_url.rstrip("/") + CHAT_PATH
        self._timeout = timeout_seconds
        self._model_name = model_name

    def ask(self, question: ChatRequest) -> ChatAnswer:
        request = urllib.request.Request(
            self._url,
            data=json.dumps(question.payload()).encode("utf-8"),
            headers=JSON_HEADERS,
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                body = json.loads(response.read())
            choice = body["choices"][0]

            return ChatAnswer(
                model=body.get("model"),
                content=choice["message"]["content"],
                complete=choice.get("finish_reason") != CUT,
            )
        except TimeoutError:
            self.fail(ErrorCode.REQUEST_TIMEOUT)
        except urllib.error.URLError as problem:
            timed_out = isinstance(problem.reason, TimeoutError)
            self.fail(
                ErrorCode.REQUEST_TIMEOUT
                if timed_out
                else ErrorCode.SERVICE_UNAVAILABLE
            )
        except (OSError, http.client.HTTPException):
            self.fail(ErrorCode.SERVICE_UNAVAILABLE)
        except (ValueError, KeyError, IndexError, TypeError):
            self.fail(ErrorCode.INTERNAL_SERVER_ERROR)

    def fail(self, code: ErrorCode):
        raise ModelServiceError(code, model_name=self._model_name) from None
