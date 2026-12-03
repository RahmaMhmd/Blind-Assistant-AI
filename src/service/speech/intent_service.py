from .command_list import CommandList
from .constants import MISSING_KEY, UNKNOWN_INTENT
from .intent_types import IntentEngine
from .schemas import ClassifyResponse
from .slots import SlotExtractor


class IntentService:
    """unsupported or unknown intents always come back as UNKNOWN"""

    def __init__(self, engine: IntentEngine, slots: SlotExtractor, commands: CommandList):
        self.engine = engine
        self.slots = slots
        self._commands = commands

    def classify(self, text: str, language: str) -> ClassifyResponse:
        prediction = self.engine.classify(text, language)

        if not self._commands.is_supported(prediction.intent):
            return ClassifyResponse(
                intent=UNKNOWN_INTENT,
                confidence=prediction.confidence,
                entities={},
                requiresClarification=False,
                isSupported=False,
            )

        entities = {**prediction.entities, **self.slots.extract(text, prediction.intent)}
        return ClassifyResponse(
            intent=prediction.intent,
            confidence=prediction.confidence,
            entities=entities,
            requiresClarification=MISSING_KEY in entities,
            isSupported=True,
        )
