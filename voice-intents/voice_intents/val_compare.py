from .files import path, read_csv
from .val_metrics import check_reopen_limits, fmt_pct


def load_baseline_rows(vcfg, model_name, mode):
    rel = vcfg["paths"].get("baseline_csv")
    if not rel or not path(rel).exists():
        return []
    return [r for r in read_csv(rel) if r.get("model") == model_name and r.get("mode") == mode]


def ask_confirm_rows(rows, vcfg):
    cmd_kinds = set(vcfg["kinds"]["command"])
    nc_kinds = set(vcfg["kinds"]["non_command"])
    q_cmd = [r for r in rows if r["source"] == "clean" and r["kind"] in cmd_kinds]
    a_cmd = [r for r in rows if r["kind"] in cmd_kinds]
    q_nc = [r for r in rows if r["source"] == "clean" and r["kind"] in nc_kinds]
    a_nc = [r for r in rows if r["kind"] in nc_kinds]
    cnt = lambda items, f: (sum(int(r.get(f, 0)) for r in items), len(items))
    return [
        ("commands_recovered_by_ask_confirm_quiet", cnt(q_cmd, "ask_confirm_correct")),
        ("commands_recovered_by_ask_confirm_all_snr", cnt(a_cmd, "ask_confirm_correct")),
        ("non_command_got_ask_confirm_quiet", cnt(q_nc, "ask_confirm_non_cmd")),
        ("non_command_got_ask_confirm_all_incl_broadcast", cnt(a_nc, "ask_confirm_non_cmd")),
    ]


def compare_r1_r2_table(r1_rows, r2_rows, vcfg):
    r1_map = {x["name"]: x for x in check_reopen_limits(r1_rows, vcfg)} if r1_rows else {}
    r2_list = check_reopen_limits(r2_rows, vcfg)
    lines = [
        "| metric | limit | run 1 (r1) | run 2 (r2) | r2 status |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in r2_list:
        b = r1_map.get(item["name"])
        b_txt = fmt_pct(b["count"], b["total"]) if b else "not verified"
        status = "crossed" if item["crossed"] else "not crossed"
        lines.append(f"| {item['name']} | {item['limit']} | {b_txt} | {fmt_pct(item['count'], item['total'])} | {status} |")
    r1_ac = dict(ask_confirm_rows(r1_rows, vcfg)) if r1_rows else {}
    for label, (c2, n2) in ask_confirm_rows(r2_rows, vcfg):
        b_txt = fmt_pct(*r1_ac[label]) if label in r1_ac else "0/0 (not in r1)"
        lines.append(f"| {label} | track | {b_txt} | {fmt_pct(c2, n2)} | info |")
    return "\n".join(lines)
