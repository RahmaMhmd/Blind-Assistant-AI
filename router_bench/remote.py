import base64
import io
import json
import time
import urllib.request
from pathlib import Path

from .data import load_image, load_rows
from .parse import read_reply
from .store import save
from .two_stage import decide
from .score import score_row, summarize
from .serve import base_url, gpu_used_gb, weights_gb
from .settings import load_features, load_settings, system_prompt


def schema(cfg: dict, features: list[str], has_image: bool = True) -> dict:
    if cfg.get("reply_style") == "flat":
        moves = [a for a in cfg["actions"] if a != cfg["expect_feature"]] + features
        if not has_image:
            moves.remove(cfg["expect_answer"])
        props = {"action": {"enum": moves}, "text": {"type": "string"}}
        return {"type": "object", "properties": props, "required": ["action"], "additionalProperties": False}
    props = {"action": {"enum": cfg["actions"]}, "feature": {"enum": features}, "text": {"type": "string"}}
    return {"type": "object", "properties": props, "required": ["action"], "additionalProperties": False}


def image_part(row, cfg: dict) -> list[dict]:
    image = load_image(row.image, cfg["image_max_side"])
    if image is None:
        return []
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
    return [{"type": "image_url", "image_url": {"url": url}}]


def body(row, cfg: dict, system: str, features: list[str], model_id: str) -> dict:
    v, rules = cfg["vllm"], schema(cfg, features, row.image is not None)
    user = image_part(row, cfg) + [{"type": "text", "text": row.question}]
    return {"model": model_id, "max_tokens": v["max_tokens"], "temperature": v["temperature"],
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema", "json_schema": {"name": v["schema_name"], "schema": rules}}}


def staged(row, cfg: dict, model_id: str, features: dict) -> tuple[str, float, int, dict]:
    v = cfg["vllm"]

    def call(system: str, rules: dict, with_image: bool):
        user = (image_part(row, cfg) if with_image else []) + [{"type": "text", "text": row.question}]
        return ask({"model": model_id, "max_tokens": v["max_tokens"], "temperature": v["temperature"],
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    "response_format": {"type": "json_schema", "json_schema": {"name": v["schema_name"],
                                                                                "schema": rules}}}, cfg)
    return decide(row, cfg, features, call)


def ask(payload: dict, cfg: dict) -> tuple[str, float, int]:
    request = urllib.request.Request(base_url(cfg) + "/v1/chat/completions", json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=cfg["vllm"]["request_seconds"]) as answer:
        reply = json.loads(answer.read())
    ms = (time.perf_counter() - start) * 1000
    return reply["choices"][0]["message"]["content"], ms, reply["usage"]["completion_tokens"]


def run_remote(name: str, key: str, csv_path: Path, out_root: Path, startup_s: float = 0, on_row=None) -> dict:
    cfg = load_settings()
    if (out_root / name).exists():
        raise FileExistsError(f"{name} was used before so pick a new run name")
    features, system = list(load_features(cfg)), system_prompt(cfg)
    model_id, rows, done = cfg["vllm"]["models"][key], load_rows(csv_path, cfg), []
    for row in rows[: cfg["warmup_rows"]]:
        staged(row, cfg, model_id, load_features(cfg))
    for index, row in enumerate(rows, 1):
        if cfg.get("pipeline") == "two_stage":
            raw, ms, tokens, reply = staged(row, cfg, model_id, load_features(cfg))
        else:
            raw, ms, tokens = ask(body(row, cfg, system, features, model_id), cfg)
            reply = read_reply(raw, cfg["actions"], features, cfg)
        done.append({"id": row.id, "question": row.question, "expected_action": row.expected_action,
                     "expected_feature": row.expected_feature, "safety_critical": row.safety_critical,
                     "raw_output": raw, **reply, **score_row(row, reply, cfg), "latency_ms": round(ms),
                     "new_tokens": tokens, "manual_answer_ok": ""})
        if on_row:
            on_row(index, len(rows), done[-1])
    summary = {"run": name, "folder": str(out_root / name), "model": model_id, "engine": "vllm",
               "rows": len(rows), "weights_gb": weights_gb(cfg), "peak_gb": gpu_used_gb()["gpu_used_gb"],
               **gpu_used_gb(), "load_seconds": round(startup_s), "data": csv_path.parent.name, **summarize(done, cfg)}
    save(done, summary, out_root / name)
    return summary
