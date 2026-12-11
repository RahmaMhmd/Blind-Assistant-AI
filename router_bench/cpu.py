import json
import os
import resource
import time
from pathlib import Path

from .data import load_rows
from .parse import read_reply
from .score import score_row, summarize
from .settings import load_features, load_settings, system_prompt
from .store import save


def fetch(cfg: dict, key: str) -> Path:
    from huggingface_hub import snapshot_download

    lt = cfg["litert"]
    repo = lt["models"][key]
    folder = snapshot_download(repo, allow_patterns=[lt["pattern"]], local_dir=Path(lt["model_dir"]) / key)
    files = sorted(Path(folder).rglob(lt["pattern"]))
    main = [f for f in files if f.name == repo.split("/")[-1].replace(lt["repo_suffix"], lt["file_suffix"])]
    return (main or files)[0]


def open_engine(cfg: dict, model: Path):
    import litert_lm

    cpu, cache = litert_lm.Backend.CPU(), Path(cfg["litert"]["cache_dir"]).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    return litert_lm.Engine(str(model), backend=cpu, vision_backend=cpu, cache_dir=str(cache))


def ask(engine, system: str, row) -> tuple[str, float]:
    import litert_lm

    first = [litert_lm.Message.system(system)]
    quiet = litert_lm.ThinkingConfig(enable_thinking=False)
    parts = [row.question] + ([litert_lm.Content.ImageFile(absolute_path=str(row.image.resolve()))] if row.image else [])
    start = time.perf_counter()
    with engine.create_conversation(messages=first, thinking_config=quiet) as chat:
        reply = chat.send_message(litert_lm.Contents.of(*parts))
    return reply["content"][0]["text"], (time.perf_counter() - start) * 1000


def guard(reply: dict, row, cfg: dict) -> dict:
    if row.image is None and reply["action"] == cfg["expect_answer"]:
        return {**reply, "action": cfg["expect_unknown"], "text": ""}
    return reply


def rss_gb() -> float:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 2**30
    except ImportError:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def run_cpu(name: str, key: str, csv_path: Path, out_root: Path, on_row=None, on_wait=None) -> dict:
    cfg = load_settings()
    if (out_root / name).exists():
        raise FileExistsError(f"{name} was used before so pick a new run name")
    features, system, rows, done = list(load_features(cfg)), system_prompt(cfg), load_rows(csv_path, cfg), []
    if on_wait:
        on_wait("Downloading the model")
    model, t0 = fetch(cfg, key), time.time()
    if on_wait:
        on_wait("Loading the model")
    peak = 0.0
    with open_engine(cfg, model) as engine:
        load_s = time.time() - t0
        for index, row in enumerate(rows, 1):
            raw, ms = ask(engine, system, row)
            reply = guard(read_reply(raw, cfg["actions"], features, cfg), row, cfg)
            peak = max(peak, rss_gb())
            done.append({"id": row.id, "question": row.question, "expected_action": row.expected_action,
                         "expected_feature": row.expected_feature, "safety_critical": row.safety_critical,
                         "raw_output": raw, **reply, **score_row(row, reply, cfg), "latency_ms": round(ms)})
            if on_row:
                on_row(index, len(rows), done[-1])
    summary = {"run": name, "folder": str(out_root / name), "model": cfg["litert"]["models"][key],
               "engine": "litert cpu", "model_file": model.name, "rows": len(rows), "load_seconds": round(load_s), "cpus": os.cpu_count(),
               "gpus": [f"CPU x{os.cpu_count()}"], "peak_gb": round(peak, 2), "weights_gb": round(model.stat().st_size / 2**30, 2),
               "data": csv_path.parent.name, **summarize(done, cfg)}
    save(done, summary, out_root / name)
    return summary
