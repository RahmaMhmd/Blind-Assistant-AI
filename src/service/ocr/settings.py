from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

OCR_CONFIGS = Path(__file__).resolve().parents[3] / "configs/ocr"
DEFAULT_PROMPT = OCR_CONFIGS / "prompt.txt"
DEFAULT_HINT = OCR_CONFIGS / "hint.txt"
MAX_JPEG_QUALITY = 95


class OcrModelSettings(BaseSettings):
    """read the server ocr model settings from env"""

    model_config = SettingsConfigDict(
        env_prefix="AI_OCR_",
        env_file=".env",
        extra="ignore",
    )

    # empty means no vllm server so the service keeps the sample engine
    vlm_base_url: str = ""
    vlm_model: str = "Qwen/Qwen3.5-9B"
    model_version: str = "fp8"
    max_tokens: int = Field(default=2500, gt=0)
    temperature: float = Field(default=0.0, ge=0)
    # same photo size as the DEC-ocr-01 run
    image_max_side: int = Field(default=1280, gt=0)
    jpeg_quality: int = Field(default=90, gt=0, le=MAX_JPEG_QUALITY)
    prompt_path: Path = DEFAULT_PROMPT
    hint_path: Path = DEFAULT_HINT
    # empty command means no small reader and then every number is said as not sure
    letters_command: str = "tesseract"
    letters_languages: str = "ara+eng"
    # empty means the data that came with the program
    letters_data: str = ""
    # more pixels than the big model because small letters need them
    letters_max_side: int = Field(default=2000, gt=0)
    letters_timeout_seconds: float = Field(default=10.0, gt=0)
    letters_min_confidence: float = Field(default=60.0, ge=0, le=100)

    def missing(self) -> list[str]:
        needed = {
            "AI_OCR_VLM_BASE_URL": self.vlm_base_url,
            "AI_OCR_VLM_MODEL": self.vlm_model,
        }

        return [name for name, value in needed.items() if not value.strip()]
