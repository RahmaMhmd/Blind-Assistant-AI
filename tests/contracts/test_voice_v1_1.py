import pytest
from pydantic import ValidationError
from src.contracts import (
    CLOUD_TRANSCRIBE_ERROR_CODES,
    VOICE_INTENT_MAPPING,
    CloudTranscribeRequest,
    CloudTranscribeResponse,
    ErrorCode,
    LocalVoiceIntent,
    LocalVoiceResult,
    VoiceDecisionStatus,
    VoiceIntent,
    contract_version,
)
from src.contracts.catalog import ENUMS_FILE, SUCCESS_FIXTURES_DIR, read_json


# def test_contract_version_bumped_to_1_1_0():
#     assert contract_version() == "1.1.0"


def test_voice_v1_1_enums_and_mapping_match_contract():
    data = read_json(ENUMS_FILE)
    assert data["VoiceIntentDeprecated"] is True
    assert [m.value for m in LocalVoiceIntent] == data["LocalVoiceIntent"]
    assert [m.value for m in VoiceDecisionStatus] == data["VoiceDecisionStatus"]
    assert len(LocalVoiceIntent) == 19
    assert {k.value: v.value for k, v in VOICE_INTENT_MAPPING.items()} == data["VoiceIntentMapping"]
    assert set(VOICE_INTENT_MAPPING) == set(VoiceIntent)


@pytest.mark.parametrize("status", list(VoiceDecisionStatus))
def test_local_voice_success_fixtures_validate(status):
    raw = read_json(f"{SUCCESS_FIXTURES_DIR}/local_voice_{status.value}.json")
    parsed = LocalVoiceResult.model_validate(raw)
    assert parsed.status == status
    assert parsed.model_dump(mode="json") == raw


def test_cloud_transcribe_fixture_and_consent():
    raw = read_json(f"{SUCCESS_FIXTURES_DIR}/cloud_transcribe.json")
    parsed = CloudTranscribeResponse.model_validate(raw)
    assert parsed.model_dump(mode="json") == raw
    assert CloudTranscribeRequest(consent=True).consent is True
    with pytest.raises(ValidationError):
        CloudTranscribeRequest(consent=False)
    assert {ErrorCode(code) for code in CLOUD_TRANSCRIBE_ERROR_CODES} <= set(ErrorCode)
