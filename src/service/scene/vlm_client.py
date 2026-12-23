import base64
import http.client
import json
import urllib.error
import urllib.request

from src.contracts import ErrorCode

from ..errors.exceptions import ModelServiceError
from .reply import SceneReply, read_reply, response_format
from .settings import SceneSettings

CHAT_PATH = "/v1/chat/completions"
JSON_HEADERS = {"Content-Type": "application/json"}
NO_THINKING = {"enable_thinking": False}


class VlmSceneClient:
    """asks the vllm server to describe one jpeg photo"""

    def __init__(self, settings: SceneSettings):
        self._cfg = settings
        self._url = settings.vlm_base_url.rstrip("/") + CHAT_PATH
        self._prompt = settings.prompt_path.read_text(encoding="utf-8")

    def describe(self, image: bytes) -> SceneReply:
        request = urllib.request.Request(
            self._url,
            data=json.dumps(self._payload(image)).encode("utf-8"),
            headers=JSON_HEADERS,
            method="POST",
        )

        try:
            with urllib.request.urlopen(
                request, timeout=self._cfg.timeout_seconds
            ) as response:
                body = json.loads(response.read())
            content = body["choices"][0]["message"]["content"]
        except TimeoutError:
            self._fail(ErrorCode.REQUEST_TIMEOUT)
        except urllib.error.URLError as problem:
            timed_out = isinstance(problem.reason, TimeoutError)
            self._fail(
                ErrorCode.REQUEST_TIMEOUT
                if timed_out
                else ErrorCode.SERVICE_UNAVAILABLE
            )
        except (OSError, http.client.HTTPException):
            self._fail(ErrorCode.SERVICE_UNAVAILABLE)
        except (ValueError, KeyError, IndexError, TypeError):
            self._fail(ErrorCode.INTERNAL_SERVER_ERROR)

        return read_reply(content, self._cfg.model_name)

    def _fail(self, code: ErrorCode):
        raise ModelServiceError(code, model_name=self._cfg.model_name) from None

    def _payload(self, image: bytes) -> dict:
        encoded = base64.b64encode(image).decode("ascii")
        photo = {"url": f"data:image/jpeg;base64,{encoded}"}

        return {
            "model": self._cfg.vlm_model,
            "temperature": self._cfg.temperature,
            "max_tokens": self._cfg.max_tokens,
            "chat_template_kwargs": NO_THINKING,
            "response_format": response_format(),
            "messages": [
                {"role": "system", "content": self._prompt},
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": photo}],
                },
            ],
        }
