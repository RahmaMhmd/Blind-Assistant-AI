import logging

from src.contracts import ErrorCode
from src.contracts.models import MAX_CONFIDENCE

from ..ocr.letters import LetterReader
from ..ocr.mirror import right_way
from ..ocr.numbers import warning
from ..ocr.prompt import load_prompt
from ..ocr.reply import read_blocks
from ..ocr.settings import OcrModelSettings
from ..scene.photo import shrink_photo
from ..vllm.chat import ChatRequest, VllmChat
from .ocr import PARAGRAPH, OcrLine

logger = logging.getLogger(__name__)
NAME_PREFIX = "ocr-"
HINT_MARK = "{hint}"
NOT_ALL = "الورقة طويلة وما قريتهاش كلها. صور الجزء اللي فاضل لوحده."


def reported_name(vlm_model: str) -> str:
    """the name comes from the model id so it can not tell another model"""
    return NAME_PREFIX + vlm_model.rsplit("/", 1)[-1].lower()


class QwenOcrEngine:
    """the small reader gives a hint first and checks the numbers after

    confidence is always full because the model gives no score
    """

    def __init__(self, settings: OcrModelSettings, timeout_seconds: float):
        self._cfg = settings
        self.model_name = reported_name(settings.vlm_model)
        self._prompt = load_prompt(settings.prompt_path)
        self._hint = load_prompt(settings.hint_path)
        self._letters = LetterReader(settings)
        self._chat = VllmChat(settings.vlm_base_url, timeout_seconds, self.model_name)

    def read(self, image: bytes) -> list[OcrLine]:
        cfg = self._cfg
        photo = shrink_photo(image, cfg.image_max_side, cfg.jpeg_quality)
        small = self._letters.read(shrink_photo(image, cfg.letters_max_side, cfg.jpeg_quality))
        hint = self._hint.replace(HINT_MARK, small.text.replace("<", " ")) if small.text else ""
        answer = self._chat.ask(
            ChatRequest(
                model=cfg.vlm_model,
                prompt=self._prompt + hint,
                image=photo,
                max_tokens=cfg.max_tokens,
                temperature=cfg.temperature,
            )
        )

        if answer.model != cfg.vlm_model:
            logger.error("ocr asked %s but %s answered", cfg.vlm_model, answer.model)
            self._chat.fail(ErrorCode.INTERNAL_SERVER_ERROR)

        if not isinstance(answer.content, str):
            self._chat.fail(ErrorCode.INTERNAL_SERVER_ERROR)

        lines = [
            _line(right_way(block.text, small.text), block.blockType)
            for block in read_blocks(answer.content)
        ]
        doubt = warning("\n".join(line.text for line in lines), small.numbers)

        if doubt:
            lines.insert(0, _line(doubt))
        if lines and not answer.complete:
            lines.append(_line(NOT_ALL))

        return lines


def _line(text: str, kind: str = PARAGRAPH) -> OcrLine:
    return OcrLine(text, MAX_CONFIDENCE, kind)
