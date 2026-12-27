import logging
from concurrent.futures import ThreadPoolExecutor

from ..errors.exceptions import ModelServiceError
from ..vllm.chat import ChatRequest, VllmChat
from .grammar import danger_grammar, scene_grammar
from .reply import BAD_PHOTO, SceneReply, SeenThing, read_dangers, read_reply
from .settings import SceneSettings
from .words import SceneWords

logger = logging.getLogger(__name__)
PLACES_MARK = "{places}"
DANGERS_MARK = "{dangers}"
LOOKS = 2


class VlmSceneClient:
    """asks the vllm server to describe one jpeg photo"""

    def __init__(self, settings: SceneSettings):
        self._cfg = settings
        self._chat = VllmChat(
            settings.vlm_base_url, settings.timeout_seconds, settings.model_name
        )
        self._words = SceneWords(settings.words_path)
        self._places = self._words.places
        self._prompt = settings.prompt_path.read_text(encoding="utf-8").replace(
            PLACES_MARK, ", ".join(self._places)
        )
        self._danger_prompt = settings.danger_path.read_text(encoding="utf-8").replace(
            DANGERS_MARK, ", ".join(self._words.dangers)
        )

    def describe(self, image: bytes) -> SceneReply:
        if not self._cfg.second_look:
            return self._scene(image)

        with ThreadPoolExecutor(LOOKS) as pool:
            scene, dangers = pool.submit(self._scene, image), pool.submit(self._dangers, image)
            reply, found = scene.result(), dangers.result()

        return reply if reply.status in BAD_PHOTO else self._join(reply, found)

    def _scene(self, image: bytes) -> SceneReply:
        content = self._ask(image, self._prompt, scene_grammar(self._places))

        return read_reply(content, self._places, self._cfg.model_name)

    def _dangers(self, image: bytes) -> list[SeenThing]:
        try:
            grammar = danger_grammar(self._words.dangers)

            return read_dangers(self._ask(image, self._danger_prompt, grammar))
        except ModelServiceError as problem:
            logger.warning("second look failed with %s", problem.error_code.value)

            return []

    def _join(self, reply: SceneReply, found: list[SeenThing]) -> SceneReply:
        """only a danger that the first look did not warn about is added"""
        known = {self._words.family(thing.name) for thing in reply.hazards}
        new = [thing for thing in found if self._words.family(thing.name) not in known]

        return reply.model_copy(update={"hazards": [*reply.hazards, *new]})

    def _ask(self, image: bytes, prompt: str, grammar: str) -> object:
        question = ChatRequest(
            model=self._cfg.vlm_model,
            prompt=prompt,
            image=image,
            max_tokens=self._cfg.max_tokens,
            temperature=self._cfg.temperature,
            grammar=grammar,
        )

        return self._chat.ask(question).content
