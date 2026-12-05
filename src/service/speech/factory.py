from src.evaluation.normalization import get_normalizer

from .asr_service import AsrService
from .calibrated_engine import CalibratedIntentEngine
from .command_list import load_command_list
from .faster_whisper_engine import FasterWhisperEngine
from .intent_rules import load_rule_engine
from .intent_service import IntentService
from .postprocess import load_post_processor
from .serving_card import load_card
from .settings import RULES_BACKEND, TRANSFORMER_BACKEND, SpeechSettings
from .slots import SlotExtractor, load_slot_extractor


def _need(value, name: str) -> str:
    if not value:
        raise ValueError(f"{name} is not set")
    return value


def build_intent_service(settings: SpeechSettings) -> IntentService:
    commands = load_command_list(settings.command_list_path)
    normalize = get_normalizer()

    if settings.slot_rules_path:
        slots = load_slot_extractor(settings.slot_rules_path, commands, normalize)
    else:
        slots = SlotExtractor([], commands, normalize)

    if settings.intent_backend == RULES_BACKEND:
        engine = load_rule_engine(_need(settings.intent_rules_path, "intent_rules_path"), normalize)
    elif settings.intent_backend == TRANSFORMER_BACKEND:
        from .transformer_scorer import TransformerScorer

        model_dir = _need(settings.intent_model_dir, "intent_model_dir")
        card = load_card(model_dir)
        scorer = TransformerScorer(model_dir)
        engine = CalibratedIntentEngine(scorer, scorer.labels, card)
    else:
        raise ValueError(f"unknown intent backend {settings.intent_backend}")

    return IntentService(engine, slots, commands)


def build_asr_service(settings: SpeechSettings) -> AsrService:
    model_path = _need(settings.asr_model_path, "asr_model_path")
    card = load_card(model_path)
    engine = FasterWhisperEngine(
        model_path,
        card,
        settings.asr_device,
        settings.asr_compute_type,
        max_tokens_per_second=settings.asr_max_tokens_per_second,
        min_max_tokens=settings.asr_min_max_tokens,
    )
    post = None
    if settings.postprocess_enabled:
        post = load_post_processor(settings.lexicon_path, get_normalizer())
    return AsrService(engine, post, max_word_repeats=settings.asr_max_word_repeats)
