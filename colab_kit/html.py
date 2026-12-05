from html import escape

STYLE = """<style>
.ck{font-family:system-ui,sans-serif;border:1px solid #8884;border-radius:12px;padding:14px;max-width:760px}
.ck h4{margin:0 0 8px;display:flex;align-items:center;gap:8px}
.ck .dot{width:10px;height:10px;border-radius:50%;background:#22c55e;animation:ckp 1.2s infinite}
.ck .dot.idle{background:#f59e0b;animation:none}.ck .dot.done{background:#3b82f6;animation:none}
.ck .dot.fail{background:#ef4444;animation:none}
.ck .bar{height:14px;border-radius:7px;background:#8883;overflow:hidden}
.ck .fill{height:100%;background:repeating-linear-gradient(45deg,#6366f1,#6366f1 10px,#818cf8 10px,#818cf8 20px);
background-size:28px 28px;animation:cks 0.8s linear infinite;transition:width .4s}
.ck .fill.still{animation:none}.ck .meta{display:flex;justify-content:space-between;font-size:13px;margin:6px 0}
.ck pre{margin:8px 0 0;font-size:12px;max-height:170px;overflow:auto;white-space:pre-wrap;opacity:.85}
@keyframes ckp{0%{box-shadow:0 0 0 0 #22c55e88}100%{box-shadow:0 0 0 10px #22c55e00}}
@keyframes cks{to{background-position:28px 0}}
</style>"""
LABELS = {"run": "Working", "idle": "No output for a while", "done": "Done", "fail": "Failed"}


def clock(seconds: float) -> str:
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes:02d}:{rest:02d}"


def render(state: dict) -> str:
    percent = max(0.0, min(100.0, state["percent"]))
    moving = "" if state["mode"] == "run" else " still"
    lines = escape("\n".join(state["lines"]))
    return (
        f'{STYLE}<div class="ck"><h4><span class="dot {state["mode"]}"></span>'
        f'{escape(state["title"])} - {LABELS[state["mode"]]}</h4>'
        f'<div class="bar"><div class="fill{moving}" style="width:{percent:.0f}%"></div></div>'
        f'<div class="meta"><span>{escape(state["step"])}</span>'
        f'<span>{percent:.0f}% - {clock(state["elapsed"])}</span></div><pre>{lines}</pre></div>'
    )
