import time

from IPython.display import HTML, display

from .style import CSS, ring, tiles

PILLS = {"wait": ("wait", "Loading"), "go": ("", "Running"), "stop": ("stop", "Done")}


class Live:
    def __init__(self, name: str):
        self.name, self.start = name, time.time()
        self.stats = {"Good JSON": 0, "Said unknown": 0, "Made up": 0, "Last ms": 0}
        self.handle = display(HTML(self.page("wait", "Starting the model", 0)), display_id=True)

    def row(self, index: int, total: int, result: dict) -> None:
        stats = self.stats
        stats["Good JSON"] += bool(result["json_valid"])
        stats["Said unknown"] += result["action"] == "unknown"
        stats["Made up"] += result["made_up"] is True
        stats["Last ms"] = result["latency_ms"]
        self.handle.update(HTML(self.page("go", f"Question {index} of {total}", index / total)))

    def wait(self, step: str) -> None:
        self.handle.update(HTML(self.page("wait", step, 0)))

    def done(self) -> None:
        self.handle.update(HTML(self.page("stop", "All questions done", 1.0)))

    def page(self, mode: str, step: str, part: float) -> str:
        minutes, seconds = divmod(int(time.time() - self.start), 60)
        css, word = PILLS[mode]
        dots = '<span class="dots"><span></span><span></span><span></span></span>' if mode == "wait" else ""
        bar = f'<div class="track"><div class="run" style="width:{max(3, round(part * 100))}%"></div></div>'
        items = list(self.stats.items()) + [("Time", f"{minutes}m {seconds:02d}s")]
        return (f'{CSS}<div class="rb"><div class="head"><div class="name">{self.name}</div>'
                f'<div class="pill {css}">{word}{dots}</div></div><div class="main">{ring(part, mode == "wait")}'
                f'<div class="side"><div class="label">{step}</div>{bar}</div></div>{tiles(items)}</div>')
