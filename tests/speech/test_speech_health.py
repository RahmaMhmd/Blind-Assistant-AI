from src.service.routes.paths import HEALTH_PATH
from src.service.speech.constants import INTENT_FEATURE, TRANSCRIBE_FEATURE


def test_health_lists_speech_features_apart_from_inference_features(make_speech_client):
    body = make_speech_client().get(HEALTH_PATH).json()

    assert body["speechFeatures"] == sorted([INTENT_FEATURE, TRANSCRIBE_FEATURE])
    assert INTENT_FEATURE not in body["features"]
