from ..vllm.chat import ChatRequest, VllmChat
from .reply import SceneReply, read_reply, response_format
from .settings import SceneSettings


class VlmSceneClient:
    """asks the vllm server to describe one jpeg photo"""

    def __init__(self, settings: SceneSettings):
        self._cfg = settings
        self._chat = VllmChat(
            settings.vlm_base_url, settings.timeout_seconds, settings.model_name
        )
        self._prompt = settings.prompt_path.read_text(encoding="utf-8")

    def describe(self, image: bytes) -> SceneReply:
        answer = self._chat.ask(
            ChatRequest(
                model=self._cfg.vlm_model,
                prompt=self._prompt,
                image=image,
                response_format=response_format(),
                max_tokens=self._cfg.max_tokens,
                temperature=self._cfg.temperature,
            )
        )

        return read_reply(answer.content, self._cfg.model_name)
