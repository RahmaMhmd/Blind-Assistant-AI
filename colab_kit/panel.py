import re
import threading
import time
from collections import deque

from .html import render
from .settings import load_settings


class Panel:
    def __init__(self, title: str, show=None):
        self.cfg = load_settings()["ui"]
        self.state = {"title": title, "step": "starting", "percent": 0.0, "mode": "run", "elapsed": 0.0,
                      "lines": deque(maxlen=self.cfg["log_lines"])}
        self.pattern = re.compile(self.cfg["percent_pattern"])
        self.started = self.touched = time.time()
        self.show = show or _notebook_show()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._beat, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, kind, error, trace):
        stopped = kind is KeyboardInterrupt
        self.finish(ok=error is None or stopped, note="stopped by you" if stopped else str(error or ""))
        return False

    def step(self, name: str, percent: float | None = None) -> None:
        self.state["step"] = name
        if percent is not None:
            self.state["percent"] = percent
        self._mark()

    def log(self, line: str) -> None:
        self.state["lines"].append(line.rstrip())
        found = self.pattern.findall(line)
        if found:
            self.state["percent"] = float(found[-1])
        self._mark()

    def finish(self, ok: bool = True, note: str = "") -> None:
        self.stop.set()
        self.state["mode"] = "done" if ok else "fail"
        self.state["percent"] = 100.0 if ok else self.state["percent"]
        if note:
            self.state["lines"].append(note)
        self._draw()

    def _mark(self) -> None:
        self.touched = time.time()
        self.state["mode"] = "run"

    def _draw(self) -> None:
        self.state["elapsed"] = time.time() - self.started
        self.show(self.state)

    def _beat(self) -> None:
        while not self.stop.wait(self.cfg["refresh_seconds"]):
            if time.time() - self.touched > self.cfg["idle_after_seconds"]:
                self.state["mode"] = "idle"
            self._draw()


def _notebook_show():
    from IPython.display import HTML, display

    handle = display(HTML(""), display_id=True)
    return lambda state: handle.update(HTML(render(state)))
