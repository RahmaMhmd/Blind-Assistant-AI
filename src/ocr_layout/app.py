"""small service that runs PaddleOCR-VL layout inside its own venv

the main service calls POST /layout with the raw image bytes and gets
ordered heading and paragraph blocks back
"""

import asyncio
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from .extract import PARSING_KEY, SCORE_KEY, mean_layout_score, page_blocks

VL_BACKEND = "vllm-server"


def build_pipeline(vllm_url: str, model_name: str):
    from paddleocr import PaddleOCRVL

    return PaddleOCRVL(
        vl_rec_backend=VL_BACKEND,
        vl_rec_server_url=vllm_url,
        vl_rec_api_model_name=model_name,
    )


def run_pipeline(pipeline, image: bytes) -> dict:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "page.jpg"
        path.write_bytes(image)
        results = list(pipeline.predict(str(path)))

    if not results:
        return {"blocks": [], "confidence": 0.0}

    res = results[0].json["res"]

    return {
        "blocks": [
            {"blockType": block.blockType, "text": block.text}
            for block in page_blocks(res[PARSING_KEY])
        ],
        "confidence": mean_layout_score(res.get(SCORE_KEY, {})),
    }


def create_app(pipeline) -> FastAPI:
    app = FastAPI(title="ocr-layout")

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.post("/layout")
    async def layout(request: Request) -> dict:
        image = await request.body()
        if not image:
            raise HTTPException(status_code=400, detail="empty image")

        return await asyncio.to_thread(run_pipeline, pipeline, image)

    return app