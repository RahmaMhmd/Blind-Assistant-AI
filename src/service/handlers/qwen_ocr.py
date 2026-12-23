import logging

from src.contracts import ErrorCode
from src.contracts.models import MAX_CONFIDENCE

from ..ocr.prompt import load_prompt
from ..ocr.reply import read_reply, response_format
from ..ocr.settings import OcrModelSettings
from ..scene.photo import shrink_photo
from ..vllm.chat import ChatRequest, VllmChat
from .ocr import OcrLine

logger = logging.getLogger(__name__)
NAME_PREFIX = "ocr-"


def reported_name(vlm_model: str) -> str:
    """the name comes from the model id so it can not tell another model"""
    return NAME_PREFIX + vlm_model.rsplit("/", 1)[-1].lower()


class QwenOcrEngine:
    """confidence is always full because the model gives no score"""

    def __init__(self, settings: OcrModelSettings, timeout_seconds: float):
        self._cfg = settings
        self.model_name = reported_name(settings.vlm_model)
        self._prompt = load_prompt(settings.prompt_path)
        self._chat = VllmChat(settings.vlm_base_url, timeout_seconds, self.model_name)

    def read(self, image: bytes) -> list[OcrLine]:
        cfg = self._cfg
        answer = self._chat.ask(
            ChatRequest(
                model=cfg.vlm_model,
                prompt=self._prompt,
                image=shrink_photo(image, cfg.image_max_side, cfg.jpeg_quality),
                response_format=response_format(),
                max_tokens=cfg.max_tokens,
                temperature=cfg.temperature,
            )
        )

        if answer.model != cfg.vlm_model:
            logger.error("ocr asked %s but %s answered", cfg.vlm_model, answer.model)
            self._chat.fail(ErrorCode.INTERNAL_SERVER_ERROR)

        reply = read_reply(answer.content, self.model_name)

        if not reply.same_words():
            logger.warning("ocr text and blocks have different words so blocks are used")

        return [
            OcrLine(block.text, MAX_CONFIDENCE, block.blockType)
            for block in reply.blocks
        ]
