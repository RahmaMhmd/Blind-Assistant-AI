from datetime import date
from .val_compare import ask_confirm_rows
from .val_metrics import check_reopen_limits, fmt_pct


def _reopen_side_by_side(lap_rows, t2_rows, t4_rows, vcfg):
    lap_m = {x["name"]: x for x in check_reopen_limits(lap_rows, vcfg)} if lap_rows else {}
    t2_m = {x["name"]: x for x in check_reopen_limits(t2_rows, vcfg)} if t2_rows else {}
    t4_list = check_reopen_limits(t4_rows, vcfg) if t4_rows else []
    quiet_names = {"wrong_executed_quiet", "false_accept_normal_near_quiet", "correct_accept_quiet"}
    lines = ["| metric | limit | laptop r2 (VAD) | phone 2 threads | phone 4 threads | phone status |",
             "| --- | --- | --- | --- | --- | --- |"]
    for item in [x for x in t4_list if x["name"] in quiet_names]:
        nm = item["name"]
        l_txt = fmt_pct(lap_m[nm]["count"], lap_m[nm]["total"]) if nm in lap_m else "not verified"
        t2_txt = fmt_pct(t2_m[nm]["count"], t2_m[nm]["total"]) if nm in t2_m else "not verified"
        st = "crossed" if item["crossed"] else "not crossed"
        lines.append(f"| {nm} | {item['limit']} | {l_txt} | {t2_txt} | {fmt_pct(item['count'], item['total'])} | {st} |")
    l_ac = dict(ask_confirm_rows(lap_rows, vcfg)) if lap_rows else {}
    t2_ac = dict(ask_confirm_rows(t2_rows, vcfg)) if t2_rows else {}
    t4_ac = dict(ask_confirm_rows(t4_rows, vcfg)) if t4_rows else {}
    for label in ("commands_recovered_by_ask_confirm_quiet", "non_command_got_ask_confirm_quiet"):
        lt = fmt_pct(*l_ac[label]) if label in l_ac else "not verified"
        p2 = fmt_pct(*t2_ac[label]) if label in t2_ac else "not verified"
        p4 = fmt_pct(*t4_ac[label]) if label in t4_ac else "not verified"
        lines.append(f"| {label} | track | {lt} | {p2} | {p4} | info |")
    return "\n".join(lines)


def _diff_table(diffs):
    if not diffs:
        return "0 clip differences between phone and laptop r2 VAD."
    lines = ["| # | id | expected_text | laptop r2 VAD | phone | norm_same | edit_dist |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for i, d in enumerate(diffs, 1):
        lines.append(f"| {i} | {d['id']} | {d['expected']} | {d['laptop']} | {d['phone']} | {d['norm_same']} | {d['dist']} |")
    return "\n".join(lines)


def render_phone_report(dev, runs, lap_rows, pcfg, vcfg):
    lim_ms = pcfg["limits"]["short_clip_t4_warn_ms"]
    short_s = pcfg["limits"]["short_clip_max_s"]
    t4_short = runs.get("t4", {}).get("short_stats", {}).get("tot_med", 0.0)
    top_banner = (
        f"ALERT: 4-thread median total_ms for short clips (< {short_s} s) is {t4_short} ms, ABOVE {lim_ms:.0f} ms limit."
        if t4_short > lim_ms else
        f"Latency check (< {short_s} s, 4 threads): median total_ms is {t4_short} ms (within {lim_ms:.0f} ms limit)."
    )
    out = [
        "# Phone Validation Report S01 (one speaker)", "",
        top_banner, "",
        "one speaker (S01), real Android phone release APK.", "",
        f"- Date: {date.today().isoformat()}",
        f"- Device model: {dev.get('model', 'not verified')}",
        f"- Android version: {dev.get('android_version', 'not verified')}",
        f"- Total RAM: {dev.get('ram_mb', 'not verified')} MB",
        f"- Build type: {dev.get('build_type', 'release')}",
        f"- Charger state during runs: {dev.get('charger_note', 'not verified')}",
        "", "## Model load, memory, battery, and temperature", "",
        "| run | threads | load_ms | peak_rss_mb | start battery / temp | end battery / temp |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for k, label in (("t2", "2 threads"), ("t4", "4 threads")):
        if k not in runs:
            continue
        m = runs[k]["meta"]
        b = dev.get(f"battery_{k}", {})
        peak = max([float(r["rss_mb"]) for r in runs[k]["rows"]] + [float(m.get("peak_rss_mb", 0.0))])
        sb = f"{b.get('start_pct', 'not verified')}% / {b.get('start_temp_c', 'not verified')} C"
        eb = f"{b.get('end_pct', 'not verified')}% / {b.get('end_temp_c', 'not verified')} C"
        out.append(f"| {k} | {label} | {m.get('load_ms', 'not verified')} ms | {peak:.1f} MB | {sb} | {eb} |")
    out += ["", f"## Phone ASR latency (all 130 clips vs short clips < {short_s} s)", "",
            "| threads | slice | clips | decode median ms | decode p95 ms | total median ms | total p95 ms | median RTF | p95 RTF |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k, th in (("t2", "2"), ("t4", "4")):
        if k not in runs:
            continue
        for sname, st in ((f"short (< {short_s}s)", runs[k]["short_stats"]), ("all clips", runs[k]["all_stats"])):
            out.append(f"| {th} | {sname} | {st['n']} | {st['dec_med']} | {st['dec_p95']} | {st['tot_med']} | {st['tot_p95']} | {st['rtf_med']} | {st['rtf_p95']} |")
    t2_r = runs.get("t2", {}).get("rows", [])
    t4_r = runs.get("t4", {}).get("rows", [])
    out += ["", "## Reopen limits on phone text vs laptop r2 (Omnilingual v1 + Silero VAD 300 ms)", "",
            _reopen_side_by_side(lap_rows, t2_r, t4_r, vcfg)]
    for k, th in (("t2", "2 threads"), ("t4", "4 threads")):
        if k not in runs:
            continue
        raw_d, norm_d, top10 = runs[k]["diffs"]
        out += ["", f"## Transcript parity vs laptop validation_S01_r2.csv ({th})", "",
                f"- Clips with any string difference: {raw_d}/130 (after normalization: {norm_d}/130)", "",
                _diff_table(top10)]
    out += ["", "- Noise mixes and broadcast on phone: not verified (measured on laptop in validation_S01_r2.md)",
            "- Multi-speaker generalization: not verified"]
    return "\n".join(out) + "\n"
