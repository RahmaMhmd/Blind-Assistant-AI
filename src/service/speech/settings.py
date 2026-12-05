from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_COMMAND_LIST = "phase3/shared/command_list_v0.csv"
RULES_BACKEND = "rules"
TRANSFORMER_BACKEND = "transformer"


class SpeechSettings(BaseSettings):
    """speech endpoint settings from env"""

    model_config = SettingsConfigDict(
        env_prefix="AI_", env_file=".env", extra="ignore"
    )

    command_list_path: str = DEFAULT_COMMAND_LIST
    intent_backend: str = RULES_BACKEND
    intent_rules_path: str | None = None
    slot_rules_path: str | None = None
    intent_model_dir: str | None = None
    intent_timeout_seconds: float = Field(default=3.5, gt=0)
    asr_model_path: str | None = None
    asr_device: str = "cpu"
    asr_compute_type: str = "int8"
    asr_timeout_seconds: float = Field(default=8.0, gt=0)
    asr_max_tokens_per_second: float = Field(default=20.0, gt=0)
    asr_min_max_tokens: int = Field(default=32, gt=0)
    asr_max_word_repeats: int = Field(default=3, ge=1)
    max_audio_bytes: int = Field(default=2_097_152, gt=0)
    lexicon_path: str | None = None
    postprocess_enabled: bool = False
