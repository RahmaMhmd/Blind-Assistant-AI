from datetime import date
import platform
from .val_compare import compare_r1_r2_table
from .val_metrics import fmt_pct, group_by_condition_and_kind, summarize_slice


def section_table(raw_rows, vad_rows):
    raw_g, vad_g = group_by_condition_and_kind(raw_rows), group_by_condition_and_kind(vad_rows)
    keys = list(dict.fromkeys(list(raw_g) + list(vad_g)))
    lines = [
        "| source | snr | kind | raw acc_ok | vad acc_ok | raw ask_c | vad ask_c | raw repeat | vad repeat | raw acc_wrong | vad acc_wrong | raw argmax | vad argmax | raw wrong_exec | vad wrong_exec | raw false_acc | vad false_acc |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for k in keys:
        r, v = raw_g.get(k, {"n": 0}), vad_g.get(k, {"n": 0})
        rn, vn = r["n"], v["n"]
        lines.append(
            f"| {k[0]} | {k[1]} | {k[2]} | {fmt_pct(r.get('accepted_correct',0), rn)} | {fmt_pct(v.get('accepted_correct',0), vn)} | "
            f"{fmt_pct(r.get('asked_confirm',0), rn)} | {fmt_pct(v.get('asked_confirm',0), vn)} | "
            f"{fmt_pct(r.get('asked_repeat',0), rn)} | {fmt_pct(v.get('asked_repeat',0), vn)} | "
            f"{fmt_pct(r.get('accepted_wrong',0), rn)} | {fmt_pct(v.get('accepted_wrong',0), vn)} | "
            f"{fmt_pct(r.get('argmax_correct',0), rn)} | {fmt_pct(v.get('argmax_correct',0), vn)} | "
            f"{fmt_pct(r.get('wrong_executed',0), rn)} | {fmt_pct(v.get('wrong_executed',0), vn)} | "
            f"{fmt_pct(r.get('false_accept',0), rn)} | {fmt_pct(v.get('false_accept',0), vn)} |"
        )
    return "\n".join(lines)


def latency_table(results_by_model):
    lines = ["| model | mode | clips | median ms | p95 ms | median RTF | p95 RTF |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for mname, modes in sorted(results_by_model.items()):
        for mode, rows in sorted(modes.items()):
            s = summarize_slice(rows)
            lines.append(f"| {mname} | {mode} | {s['n']} | {s['decode_ms_med']} | {s['decode_ms_p95']} | {s['rtf_med']} | {s['rtf_p95']} |")
    return "\n".join(lines)


def upper_bound_table(ub_rows):
    g = group_by_condition_and_kind(ub_rows)
    lines = ["| kind | acc_ok | ask_c | repeat | acc_wrong | argmax | wrong_exec | false_acc |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k, s in g.items():
        n = s["n"]
        lines.append(
            f"| {k[2]} | {fmt_pct(s['accepted_correct'], n)} | {fmt_pct(s['asked_confirm'], n)} | "
            f"{fmt_pct(s['asked_repeat'], n)} | {fmt_pct(s['accepted_wrong'], n)} | "
            f"{fmt_pct(s['argmax_correct'], n)} | {fmt_pct(s['wrong_executed'], n)} | {fmt_pct(s['false_accept'], n)} |"
        )
    return "\n".join(lines)


def build_report(meta, ub_rows, results_by_model, baseline_by_mode, vcfg):
    out = [
        "# Validation Report S01 Run 2 (one speaker)",
        "",
        "one speaker (S01), x86 laptop hardware, not phone.",
        "Note: the near_command clips influenced the design of this change (confirm band and new out_of_scope negatives), so the new near_command numbers are optimistic.",
        "",
        f"- Date: {date.today().isoformat()}",
        f"- Hardware: x86 laptop ({platform.machine()}, {meta['cpu']}), phone latency: not verified",
        f"- Command: `{meta['command']}`",
        f"- Noise note: {meta['noise_note']}",
        f"- Broadcast note: {meta['broadcast_note']}",
        "- Thresholds: kept `data/commands.v1.json` as is (`build/proposed_thresholds_S01.json` kept as record, not applied)",
        f"- Intent model SHA256 (`build/model.json`): `{meta['hashes']['intent_model']}`",
        f"- Manifest SHA256 (`manifest.csv`): `{meta['hashes']['manifest']}`",
    ]
    for mname, digest in sorted(meta["hashes"]["asr_models"].items()):
        out.append(f"- ASR model `{mname}` SHA256: `{digest}`")
    out += ["", "## Perfect ASR upper bound (expected_text)", "", upper_bound_table(ub_rows)]
    out += ["", "## ASR latency on this x86 laptop", "", latency_table(results_by_model)]
    for mname, modes in sorted(results_by_model.items()):
        out += ["", f"## Run 1 vs Run 2 reopen limits and ask_confirm ({mname}, VAD trimmed)", "",
                compare_r1_r2_table(baseline_by_mode.get("vad", []), modes["vad"], vcfg)]
        out += ["", f"## Run 1 vs Run 2 reopen limits and ask_confirm ({mname}, raw)", "",
                compare_r1_r2_table(baseline_by_mode.get("raw", []), modes["raw"], vcfg)]
        out += ["", f"## Detailed results: Omnilingual {mname} (raw vs VAD pad {vcfg['vad']['pad_ms']} ms)", "",
                section_table(modes["raw"], modes["vad"])]
    out += ["", "- Multi-speaker generalization: not verified", "- Phone latency on S01: not verified"]
    return "\n".join(out) + "\n"
