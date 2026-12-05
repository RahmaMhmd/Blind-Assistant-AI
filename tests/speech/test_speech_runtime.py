import pytest

from src.contracts import ErrorCode
from src.service.errors.exceptions import ModelServiceError
from src.service.speech.constants import INTENT_FEATURE, TRANSCRIBE_FEATURE
from src.service.speech.runtime import SpeechRuntime
from src.service.speech.settings import SpeechSettings
from tests.speech.support import smoke_settings


def test_nothing_is_configured_by_default():
    assert SpeechRuntime(SpeechSettings()).features == []


def test_rules_paths_enable_the_intent_feature():
    assert SpeechRuntime(smoke_settings()).features == [INTENT_FEATURE]


def test_model_path_enables_the_transcribe_feature():
    runtime = SpeechRuntime(smoke_settings(asr_model_path="models/asr"))

    assert runtime.features == sorted([INTENT_FEATURE, TRANSCRIBE_FEATURE])


def test_models_are_not_loaded_when_the_runtime_is_built():
    runtime = SpeechRuntime(smoke_settings(asr_model_path="does/not/exist"))

    assert runtime.label(INTENT_FEATURE) == "speech-intent"


def test_failed_load_is_unavailable_and_can_retry(tmp_path):
    runtime = SpeechRuntime(smoke_settings(command_list_path=str(tmp_path / "later.csv")))

    with pytest.raises(ModelServiceError) as first:
        runtime.intent()
    (tmp_path / "later.csv").write_text("intent\nREPEAT\n", encoding="utf-8")

    assert first.value.error_code == ErrorCode.SERVICE_UNAVAILABLE
    assert runtime.intent() is runtime.intent()


def test_unknown_backend_is_unavailable():
    runtime = SpeechRuntime(smoke_settings(intent_backend="magic"))

    with pytest.raises(ModelServiceError):
        runtime.intent()
