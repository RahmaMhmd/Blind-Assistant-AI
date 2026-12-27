import os
from urllib.parse import urlparse

import uvicorn

from .app import build_pipeline, create_app

DEFAULT_VLM_BASE_URL = "http://127.0.0.1:8001"
DEFAULT_VLM_MODEL = "PaddlePaddle/PaddleOCR-VL"
DEFAULT_LAYOUT_URL = "http://127.0.0.1:8100"
OPENAI_PATH = "/v1"


def main() -> None:
    vlm_base = os.environ.get("AI_OCR_VLM_BASE_URL", DEFAULT_VLM_BASE_URL).rstrip("/")
    layout = urlparse(os.environ.get("AI_OCR_LAYOUT_URL", DEFAULT_LAYOUT_URL))

    pipeline = build_pipeline(
        vlm_base + OPENAI_PATH,
        os.environ.get("AI_OCR_FALLBACK_VLM_MODEL", DEFAULT_VLM_MODEL),
    )
    uvicorn.run(create_app(pipeline), host="127.0.0.1", port=layout.port)


if __name__ == "__main__":
    main()