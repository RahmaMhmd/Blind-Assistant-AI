CSS = """<style>
.rb{font-family:Inter,system-ui,sans-serif;background:linear-gradient(160deg,#14161c,#0d0f13);color:#eceef3;
border:1px solid #262a33;border-radius:20px;padding:20px 22px;max-width:680px;box-shadow:0 10px 30px #0006}
.rb .head{display:flex;align-items:center;justify-content:space-between;margin-bottom:14px}
.rb .name{font-size:18px;font-weight:650;letter-spacing:.2px}
.rb .pill{font-size:12px;padding:4px 12px;border-radius:99px;background:#1f2430;color:#9fb3ff}
.rb .pill.wait{color:#ffd27a;background:#2a2416}.rb .pill.stop{color:#7ef0b1;background:#15291f}
.rb .main{display:flex;gap:22px;align-items:center}
.rb .ring{width:96px;height:96px;flex:none}
.rb .ring .bg{stroke:#232733}.rb .ring .fg{stroke:url(#rbg);stroke-linecap:round}
.rb .ring.spin{animation:spin 1.1s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.rb .pct{font-size:20px;font-weight:700;fill:#eceef3}
.rb .side{flex:1}
.rb .label{font-size:12px;color:#8e95a3;margin-bottom:6px}
.rb .track{height:10px;background:#1c2029;border-radius:99px;overflow:hidden}
.rb .run{height:100%;border-radius:99px;background:linear-gradient(90deg,#5b8cff,#a46bff,#5b8cff);
background-size:200% 100%;animation:flow 1.6s linear infinite}
@keyframes flow{to{background-position:-200% 0}}
.rb .dots span{display:inline-block;width:6px;height:6px;margin-left:4px;border-radius:50%;background:#ffd27a;
animation:hop 1s infinite}.rb .dots span:nth-child(2){animation-delay:.15s}.rb .dots span:nth-child(3){animation-delay:.3s}
@keyframes hop{0%,80%,100%{transform:translateY(0);opacity:.4}40%{transform:translateY(-6px);opacity:1}}
.rb .grow{height:100%;border-radius:99px;animation:grow 1.4s cubic-bezier(.2,.8,.2,1)}
@keyframes grow{from{width:0}}
.rb .tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(110px,1fr));gap:10px;margin-top:16px}
.rb .tile{background:#181b22;border:1px solid #23262f;border-radius:14px;padding:10px 14px;animation:rise .6s ease-out both}
@keyframes rise{from{transform:translateY(10px);opacity:0}}
.rb .tile b{display:block;font-size:22px;font-weight:700}
.rb .tile span{font-size:12px;color:#8e95a3}
.rb .row{margin:12px 0}
.rb table{border-collapse:collapse;width:100%;font-size:13px}
.rb td,.rb th{padding:8px;border-bottom:1px solid #23262f;text-align:left;vertical-align:top}
</style>"""

GOOD, BAD, MID = "#4ade80", "#f87171", "#fbbf24"


def tiles(items: list[tuple[str, str]]) -> str:
    cells = "".join(f'<div class="tile" style="animation-delay:{i * 0.07:.2f}s"><b>{v}</b><span>{k}</span></div>'
                    for i, (k, v) in enumerate(items))
    return f'<div class="tiles">{cells}</div>'


def bar(label: str, value: float, color: str, note: str) -> str:
    width = max(2, round(value * 100))
    return (f'<div class="row"><div class="label">{label} {note}</div><div class="track">'
            f'<div class="grow" style="width:{width}%;background:{color}"></div></div></div>')


def ring(part: float, spinning: bool) -> str:
    full = 213.6
    gap = full * 0.75 if spinning else full * (1 - part)
    text = "" if spinning else f'<text x="48" y="55" text-anchor="middle" class="pct">{round(part * 100)}%</text>'
    return (f'<svg class="ring{" spin" if spinning else ""}" viewBox="0 0 96 96"><defs><linearGradient id="rbg">'
            f'<stop offset="0" stop-color="#5b8cff"/><stop offset="1" stop-color="#a46bff"/></linearGradient></defs>'
            f'<circle class="bg" cx="48" cy="48" r="34" fill="none" stroke-width="9"/>'
            f'<circle class="fg" cx="48" cy="48" r="34" fill="none" stroke-width="9" stroke-dasharray="{full}" '
            f'stroke-dashoffset="{gap:.1f}" transform="rotate(-90 48 48)"/>{text}</svg>')
