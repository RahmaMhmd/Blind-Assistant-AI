import time

from IPython.display import HTML, display

from router_bench.style import CSS, ring, tiles

PILLS = {"wait": ("wait", "Loading"), "go": ("", "Running"), "stop": ("stop", "Done")}


class OcrLive:
    def __init__(self, name: str):
        self.name, self.start, self.scores = name, time.time(), []
        self.stats = {"Photos": 0, "Empty": 0, "Errors": 0, "Last ms": 0}
        self.handle = display(HTML(self.page("wait", "Starting", 0)), display_id=True)

    def row(self, index: int, total: int, row: dict) -> None:
        self.stats["Photos"] = index
        self.stats["Empty"] += not row["output"]
        self.stats["Errors"] += bool(row["error"])
        self.stats["Last ms"] = row["latency_ms"]
        self.scores.append(row.get("f1", 1 - row.get("cer", 1)))
        self.handle.update(HTML(self.page("go", f"Photo {index} of {total}", index / total)))

    def wait(self, step: str) -> None:
        self.handle.update(HTML(self.page("wait", step, 0)))

    def done(self) -> None:
        self.handle.update(HTML(self.page("stop", "All photos done", 1.0)))

    def page(self, mode: str, step: str, part: float) -> str:
        minutes, seconds = divmod(int(time.time() - self.start), 60)
        css, word = PILLS[mode]
        dots = '<span class="dots"><span></span><span></span><span></span></span>' if mode == "wait" else ""
        bar = f'<div class="track"><div class="run" style="width:{max(3, round(part * 100))}%"></div></div>'
        average = f"{round(100 * sum(self.scores) / len(self.scores))}%" if self.scores else "-"
        items = list(self.stats.items()) + [("Score so far", average), ("Time", f"{minutes}m {seconds:02d}s")]
        return (f'{CSS}<div class="rb"><div class="head"><div class="name">{self.name}</div>'
                f'<div class="pill {css}">{word}{dots}</div></div><div class="main">{ring(part, mode == "wait")}'
                f'<div class="side"><div class="label">{step}</div>{bar}</div></div>{tiles(items)}</div>')
