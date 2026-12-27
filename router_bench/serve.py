import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def command(cfg: dict, key: str) -> list[str]:
    v = cfg["vllm"]
    args = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", v["models"][key],
            "--port", str(v["port"]), "--dtype", v["dtypes"].get(key, v["dtype"]), "--max-model-len", str(v.get("max_model_lens", {}).get(key, v["max_model_len"])),
            "--gpu-memory-utilization", str(v["memory"][key]),
            "--limit-mm-per-prompt", f'{{"image": {v["images_per_prompt"]}}}']
    quant = v["quantization"][key]
    return args + (["--quantization", quant] if quant else []) + v.get("extra_args", {}).get(key, [])


def base_url(cfg: dict) -> str:
    return f"http://127.0.0.1:{cfg['vllm']['port']}"


def start(cfg: dict, key: str, on_wait=None) -> subprocess.Popen:
    log = open(cfg["vllm"]["log_file"], "w", encoding="utf-8")
    server = subprocess.Popen(command(cfg, key), stdout=log, stderr=subprocess.STDOUT)
    deadline = time.time() + cfg["vllm"]["startup_seconds"]
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError("vLLM stopped while starting so read the end of vllm.log")
        try:
            urllib.request.urlopen(base_url(cfg) + "/health", timeout=cfg["vllm"]["poll_seconds"])
            return server
        except OSError:
            if on_wait:
                on_wait()
            time.sleep(cfg["vllm"]["poll_seconds"])
    raise TimeoutError("vLLM did not start in time")


def weights_gb(cfg: dict) -> float | None:
    found = re.findall(cfg["vllm"]["weights_pattern"], Path(cfg["vllm"]["log_file"]).read_text(errors="ignore"))
    return float(found[-1]) if found else None


def gpu_used_gb() -> dict:
    query = ["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"]
    lines = subprocess.run(query, capture_output=True, text=True).stdout.strip().splitlines()
    pairs = [line.split(", ") for line in lines if line]
    return {"gpus": [p[0] for p in pairs], "gpu_used_gb": round(sum(float(p[1]) for p in pairs) / 1024, 2)}


def log_tail(cfg: dict, lines: int = 20) -> str:
    return "\n".join(Path(cfg["vllm"]["log_file"]).read_text(errors="ignore").splitlines()[-lines:])
