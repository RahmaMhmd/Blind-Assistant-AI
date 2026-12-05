import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from .panel import Panel
from .settings import load_settings
from .tunnel import fetch_binary, open_tunnel


def log_path(root: Path) -> Path:
    return root / load_settings()["server"]["log_file"]


def service_env(cfg: dict, model_dir: Path, rules: str | None) -> dict:
    server = cfg["server"]
    env = {"AI_PORT": str(server["port"]), "AI_ASR_MODEL_PATH": str(model_dir),
           "AI_ASR_DEVICE": server["device"], "AI_ASR_COMPUTE_TYPE": server["compute_type"]}
    if rules:
        env["AI_INTENT_RULES_PATH"] = rules
    return env


def wait_ready(url: str, timeout: float, poll: float, alive) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not alive():
            raise RuntimeError("the service stopped while starting, read service.log")
        try:
            with urllib.request.urlopen(url, timeout=poll):
                return
        except (urllib.error.URLError, OSError):
            time.sleep(poll)
    raise TimeoutError("the service did not become ready")


def start_service(root: Path, model_dir: Path, rules: str | None, panel: Panel):
    cfg = load_settings()
    server = cfg["server"]
    env = {**os.environ, **service_env(cfg, model_dir, rules)}
    log = log_path(root).open("w", encoding="utf-8")
    process = subprocess.Popen([sys.executable, "-m", "src.service"], cwd=root, env=env,
                               stdout=log, stderr=subprocess.STDOUT)
    panel.step("load model and start service", 20)
    local = f"http://127.0.0.1:{server['port']}{server['health_path']}"
    wait_ready(local, server["ready_timeout_seconds"], server["poll_seconds"], lambda: process.poll() is None)
    panel.step("open public tunnel", 70)
    binary = fetch_binary(cfg["tunnel"], root)
    tunnel, url = open_tunnel(cfg["tunnel"], binary, server["port"], root / "tunnel.log")
    panel.step("service is public", 100)
    return process, tunnel, url
