from enum import Enum
from typing import Literal
from pydantic import Field, field_validator
from .enums import VoiceIntent
from .features import SupportedLanguage
from .models import MAX_CONFIDENCE, MIN_CONFIDENCE, StrictModel

CLOUD_TRANSCRIBE_OPTIONAL = True
CLOUD_TRANSCRIBE_CONSENT_REQUIRED = True
CLOUD_TRANSCRIBE_ERROR_CODES = (
    "ERR_BAD_REQUEST", "ERR_VALIDATION_FAILED", "ERR_FORBIDDEN",
    "ERR_FILE_TOO_LARGE", "ERR_UNSUPPORTED_AUDIO_FORMAT",
    "ERR_REQUEST_TIMEOUT", "ERR_SERVICE_UNAVAILABLE", "ERR_INTERNAL_SERVER_ERROR",
)


class LocalVoiceIntent(str, Enum):
    PAUSE = "pause"
    RESUME = "resume"
    CANCEL = "cancel"
    REPEAT = "repeat"
    HELP = "help"
    OPEN_SETTINGS = "open_settings"
    GO_HOME = "go_home"
    SPEECH_RATE_UP = "speech_rate_up"
    SPEECH_RATE_DOWN = "speech_rate_down"
    READ_TEXT = "read_text"
    WHAT_IN_FRONT = "what_in_front"
    DESCRIBE_SCENE = "describe_scene"
    CURRENCY = "currency"
    OBSTACLE_CHECK = "obstacle_check"
    OBSTACLE_START = "obstacle_start"
    OBSTACLE_STOP = "obstacle_stop"
    NAVIGATE_TO_PLACE = "navigate_to_place"
    READ_EXPIRY = "read_expiry"
    OUT_OF_SCOPE = "out_of_scope"


class VoiceDecisionStatus(str, Enum):
    RUN = "run"
    CONFIRM = "confirm"
    ASK_CONFIRM = "ask_confirm"
    UNAVAILABLE = "unavailable"
    REPEAT = "repeat"
    NOT_A_COMMAND = "not_a_command"


VOICE_INTENT_MAPPING: dict[VoiceIntent, LocalVoiceIntent] = {
    VoiceIntent.READ_DOCUMENT: LocalVoiceIntent.READ_TEXT,
    VoiceIntent.RECOGNIZE_CURRENCY: LocalVoiceIntent.CURRENCY,
    VoiceIntent.INDOOR_NAVIGATION: LocalVoiceIntent.NAVIGATE_TO_PLACE,
    VoiceIntent.DESCRIBE_SCENE: LocalVoiceIntent.DESCRIBE_SCENE,
    VoiceIntent.DETECT_COLOR: LocalVoiceIntent.OUT_OF_SCOPE,
    VoiceIntent.READ_TRAFFIC_SIGN: LocalVoiceIntent.OUT_OF_SCOPE,
    VoiceIntent.DETECT_OBSTACLE: LocalVoiceIntent.OBSTACLE_CHECK,
    VoiceIntent.DETECT_EXPRESSION: LocalVoiceIntent.OUT_OF_SCOPE,
}


class LocalVoiceResult(StrictModel):
    intent: LocalVoiceIntent | Literal[""]
    status: VoiceDecisionStatus
    reason: str = ""
    score: float = Field(ge=MIN_CONFIDENCE, le=MAX_CONFIDENCE)
    margin: float = Field(ge=MIN_CONFIDENCE, le=MAX_CONFIDENCE)
    slots: dict[str, str] = Field(default_factory=dict)
    asr_text: str = ""


class CloudTranscribeRequest(StrictModel):
    language: SupportedLanguage | None = None
    consent: bool = Field(default=False)

    @field_validator("consent")
    @classmethod
    def require_consent(cls, value: bool) -> bool:
        if not value:
            raise ValueError("consent must be true for optional cloud transcribe")
        return value


class CloudTranscribeResponse(StrictModel):
    transcript: str
    language: str
    confidence: float | None = Field(default=None, ge=MIN_CONFIDENCE, le=MAX_CONFIDENCE)
    model: str = Field(min_length=1)
    modelVersion: str = Field(min_length=1)
    latencyMs: int = Field(ge=0)
