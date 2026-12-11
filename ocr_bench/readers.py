import base64
import io
import json
import time
import urllib.request

from PIL import Image

from router_bench.serve import base_url


class PaddleReader:
    """PP-OCRv5 mobile the same models the phone would use"""

    def __init__(self, cfg: dict, kind: str):
        p = cfg["paddle"]
        if kind == "crops":
            from paddleocr import TextRecognition
            self._rec, self._full = TextRecognition(model_name=p["rec"], enable_mkldnn=p["mkldnn"]), None
        else:
            from paddleocr import PaddleOCR
            self._rec, self._full = None, PaddleOCR(
                text_detection_model_name=p["det"], text_recognition_model_name=p["rec"],
                use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False,
                enable_mkldnn=p["mkldnn"])

    def read(self, path) -> str:
        if self._rec is not None:
            result = next(iter(self._rec.predict(input=str(path), batch_size=1)))
            return str(result["rec_text"]).strip()
        pages = list(self._full.predict(str(path)))
        return " ".join(str(t) for t in pages[0]["rec_texts"]) if pages else ""


class VlmReader:
    def __init__(self, cfg: dict, router_cfg: dict, key: str):
        self.cfg, self.router_cfg = cfg, router_cfg
        self.model, self.prompt = router_cfg["vllm"]["models"][key], cfg["prompts"][key]

    def read(self, path) -> str:
        image = Image.open(path).convert("RGB")
        image.thumbnail((self.cfg["image_max_side"],) * 2)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=92)
        url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
        user = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": self.prompt}]
        payload = {"model": self.model, "max_tokens": self.cfg["max_tokens"],
                   "temperature": self.cfg["temperature"], "messages": [{"role": "user", "content": user}]}
        request = urllib.request.Request(base_url(self.router_cfg) + "/v1/chat/completions",
                                         json.dumps(payload).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.cfg["request_seconds"]) as answer:
            return (json.loads(answer.read())["choices"][0]["message"]["content"] or "").strip()


def timed(reader, path) -> tuple[str, float, str]:
    start = time.perf_counter()
    try:
        text, error = reader.read(path), ""
    except Exception as problem:
        text, error = "", f"{type(problem).__name__}: {problem}"[:200]
    return text, (time.perf_counter() - start) * 1000, error
