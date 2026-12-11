from pathlib import Path

import torch
import transformers

from . import model as vlm
from .data import load_image, load_rows
from .parse import read_reply
from .score import score_row, summarize
from .store import save
from .settings import load_features, load_settings, system_prompt


def ask(loaded, system: str, row, cfg: dict) -> tuple[str, float, int]:
    image = load_image(row.image, cfg["image_max_side"])
    return vlm.generate(loaded[0], loaded[1], vlm.messages(system, row.question, image), cfg["generation"])


def run_one(loaded, system: str, row, cfg: dict, features: list[str]) -> dict:
    raw, ms, tokens = ask(loaded, system, row, cfg)
    reply = read_reply(raw, cfg["actions"], features, cfg)
    return {"id": row.id, "question": row.question, "has_image": row.image is not None,
            "expected_action": row.expected_action, "expected_feature": row.expected_feature,
            "expected_answers": cfg["answers_separator"].join(row.expected_answers),
            "safety_critical": row.safety_critical, "raw_output": raw, **reply,
            **score_row(row, reply, cfg), "latency_ms": round(ms), "new_tokens": tokens,
            "manual_answer_ok": ""}


def run_bench(model_key: str, precision: str, csv_path: Path, platform: str, out_root: Path,
              name: str = "", on_row=None) -> dict:
    cfg = load_settings()
    if name and (out_root / name).exists():
        raise FileExistsError(f"{name} was used before so pick a new run name")
    features, system = list(load_features(cfg)), system_prompt(cfg)
    rows = load_rows(csv_path, cfg)
    model, processor, load_s, dtype = vlm.load(cfg["models"][model_key], precision, cfg["single_gpu"], cfg["bf16_min_major"])
    for row in rows[: cfg["warmup_rows"]]:
        ask((model, processor), system, row, cfg)
    done = []
    for index, row in enumerate(rows, 1):
        done.append(run_one((model, processor), system, row, cfg, features))
        if on_row:
            on_row(index, len(rows), done[-1])
    name = name or f"{model_key}_{precision}_{platform}_{csv_path.parent.name}"
    summary = {"run": name, "folder": str(out_root / name), "model": model_key, "precision": precision, "dtype": dtype, "platform": platform,
               "rows": len(rows), "load_seconds": round(load_s, 1), **vlm.gpu_info(),
               "torch": torch.__version__, "transformers": transformers.__version__,
               "data": csv_path.parent.name, **summarize(done, cfg)}
    save(done, summary, out_root / name)
    return summary
