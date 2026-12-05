import time
from pathlib import Path

from src.service.speech.constants import CLASSIFY_ROUTE, TRANSCRIBE_ROUTE

from .panel import Panel
from .settings import load_settings


def count_requests(lines: list[str]) -> dict[str, int]:
    return {"asr": sum(TRANSCRIBE_ROUTE in line for line in lines),
            "intent": sum(CLASSIFY_ROUTE in line for line in lines)}


def watch(log_path: Path, panel: Panel, alive) -> None:
    cfg = load_settings()["monitor"]
    panel.state["percent"] = 100.0
    while alive():
        lines = log_path.read_text(encoding="utf-8").splitlines()
        seen = count_requests(lines)
        if sum(seen.values()):
            panel.step(f"phone requests: speech {seen['asr']} and intent {seen['intent']}")
            panel.log(lines[-1])
        else:
            panel.step(cfg["idle_note"])
        time.sleep(cfg["poll_seconds"])
