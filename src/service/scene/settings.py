from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

SCENE_CONFIGS = Path(__file__).resolve().parents[3] / "configs/scene"
DEFAULT_PROMPT = SCENE_CONFIGS / "prompt.txt"
DEFAULT_DANGER = SCENE_CONFIGS / "danger.txt"
DEFAULT_WORDS = SCENE_CONFIGS / "words.json"
MAX_JPEG_QUALITY = 95


class SceneSettings(BaseSettings):
    """read scene description settings from env"""

    model_config = SettingsConfigDict(
        env_prefix="AI_SCENE_",
        env_file=".env",
        extra="ignore",
    )

    vlm_base_url: str = "http://127.0.0.1:8001"
    vlm_model: str = "Qwen/Qwen3.5-9B"
    model_name: str = "scene-qwen3.5-9b"
    model_version: str = "fp8"
    timeout_seconds: float = Field(default=10.0, gt=0)
    max_tokens: int = Field(default=200, gt=0)
    temperature: float = Field(default=0.0, ge=0)
    image_max_side: int = Field(default=1024, gt=0)
    jpeg_quality: int = Field(default=90, gt=0, le=MAX_JPEG_QUALITY)
    prompt_path: Path = DEFAULT_PROMPT
    words_path: Path = DEFAULT_WORDS
    danger_path: Path = DEFAULT_DANGER
    # asks a second time only about dangers at the same moment
    second_look: bool = True
