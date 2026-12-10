from collections import defaultdict
import numpy as np
from . import constants as c


def eval_clip(engine, row, text):
    d = engine.decide(text)
    expected = row["expected_intent"]
    accepted = d.status not in (c.REPEAT, c.ASK_CONFIRM)
    wrong_exec = d.status in (c.RUN, c.CONFIRM) and d.intent != expected
    false_acc = expected == c.OUT_OF_SCOPE and d.status not in (c.REPEAT, c.NOT_A_COMMAND, c.ASK_CONFIRM)
    ask_c = d.status == c.ASK_CONFIRM
    return {
        "status": d.status, "reason": d.reason, "pred_intent": d.intent,
        "score": round(d.score, 5), "margin": round(d.margin, 5),
        "runner_up": d.runner_up, "norm_text": d.text,
        "accepted_correct": int(accepted and d.intent == expected),
        "asked_repeat": int(d.status == c.REPEAT),
        "asked_confirm": int(ask_c),
        "ask_confirm_correct": int(ask_c and expected != c.OUT_OF_SCOPE and d.intent == expected),
        "ask_confirm_non_cmd": int(ask_c and expected == c.OUT_OF_SCOPE),
        "accepted_wrong": int(accepted and d.intent != expected),
        "argmax_correct": int(d.intent == expected),
        "wrong_executed": int(wrong_exec), "false_accept": int(false_acc),
    }


def summarize_slice(rows):
    n = len(rows)
    if n == 0:
        return {"n": 0}
    lat = [float(r["decode_ms"]) for r in rows if r.get("decode_ms", "") != ""]
    rtfs = [float(r["rtf"]) for r in rows if r.get("rtf", "") != ""]
    keys = ("accepted_correct", "asked_repeat", "asked_confirm", "ask_confirm_correct",
            "ask_confirm_non_cmd", "accepted_wrong", "argmax_correct", "wrong_executed", "false_accept")
    out = {"n": n, **{k: sum(int(r.get(k, 0)) for r in rows) for k in keys}}
    out["decode_ms_med"] = round(float(np.median(lat)), 1) if lat else 0.0
    out["decode_ms_p95"] = round(float(np.percentile(lat, 95)), 1) if lat else 0.0
    out["rtf_med"] = round(float(np.median(rtfs)), 4) if rtfs else 0.0
    out["rtf_p95"] = round(float(np.percentile(rtfs, 95)), 4) if rtfs else 0.0
    return out


def fmt_pct(count, total):
    return "0/0 (0.0%)" if total == 0 else f"{count}/{total} ({100.0 * count / total:.1f}%)"


def _sort_key(key):
    source, snr, kind = key
    order = {"clean": (0, 0), "20": (1, 0), "10": (1, 1), "5": (1, 2), "0": (1, 3), "broadcast": (2, 0)}
    return (order.get(snr, (3, 0)), source, kind)


def group_by_condition_and_kind(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[(row["source"], str(row["snr"]), row["kind"])].append(row)
    return {k: summarize_slice(buckets[k]) for k in sorted(buckets, key=_sort_key)}


def check_reopen_limits(rows, vcfg):
    limits = vcfg["reopen_limits"]
    cmd_kinds = set(vcfg["kinds"]["command"])
    nc_kinds = set(vcfg["kinds"]["reopen_non_command"])
    quiet_cmd = [r for r in rows if r["source"] == "clean" and r["kind"] in cmd_kinds]
    all_cmd = [r for r in rows if r["kind"] in cmd_kinds]
    quiet_nc = [r for r in rows if r["source"] == "clean" and r["kind"] in nc_kinds]
    all_nc = [r for r in rows if r["kind"] in nc_kinds]
    ratio = lambda items, f: (sum(int(r.get(f, 0)) for r in items), len(items))
    q_wrong, a_wrong = ratio(quiet_cmd, "wrong_executed"), ratio(all_cmd, "wrong_executed")
    q_fa, a_fa = ratio(quiet_nc, "false_accept"), ratio(all_nc, "false_accept")
    q_ok = ratio(quiet_cmd, "accepted_correct")
    return [
        {"name": "wrong_executed_quiet", "limit": f"> {limits['max_wrong_executed_rate']*100:.0f}%",
         "count": q_wrong[0], "total": q_wrong[1], "crossed": (q_wrong[0] / max(q_wrong[1], 1)) > limits["max_wrong_executed_rate"]},
        {"name": "wrong_executed_all_snr", "limit": f"> {limits['max_wrong_executed_rate']*100:.0f}%",
         "count": a_wrong[0], "total": a_wrong[1], "crossed": (a_wrong[0] / max(a_wrong[1], 1)) > limits["max_wrong_executed_rate"]},
        {"name": "false_accept_normal_near_quiet", "limit": f"> {limits['max_false_accept_rate']*100:.0f}%",
         "count": q_fa[0], "total": q_fa[1], "crossed": (q_fa[0] / max(q_fa[1], 1)) > limits["max_false_accept_rate"]},
        {"name": "false_accept_normal_near_all_snr", "limit": f"> {limits['max_false_accept_rate']*100:.0f}%",
         "count": a_fa[0], "total": a_fa[1], "crossed": (a_fa[0] / max(a_fa[1], 1)) > limits["max_false_accept_rate"]},
        {"name": "correct_accept_quiet", "limit": f"< {limits['min_quiet_correct_rate']*100:.0f}%",
         "count": q_ok[0], "total": q_ok[1], "crossed": (q_ok[0] / max(q_ok[1], 1)) < limits["min_quiet_correct_rate"]},
    ]
