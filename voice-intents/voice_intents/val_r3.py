from datetime import date
import shutil
from pathlib import Path
from .asr_runner import check_manifest_audio, sha256_file
from .engine import Engine
from .files import path, read_csv, read_json, settings, write_csv, write_text
from .val_metrics import eval_clip, fmt_pct
from .validate_run import VAL_COLS, cpu_name, load_clip_entries


def _summary_pair(rows, vcfg):
    cmd_k = set(vcfg["kinds"]["command"])
    nc_k = set(vcfg["kinds"]["reopen_non_command"])
    all_nc_k = set(vcfg["kinds"]["non_command"])

    def calc(sub_cmd, sub_nc, sub_all_nc):
        wrong = sum(int(r["wrong_executed"]) for r in sub_cmd)
        direct = sum(int(r["accepted_correct"]) for r in sub_cmd)
        recov = sum(int(r.get("ask_confirm_correct", 0)) for r in sub_cmd)
        fa = sum(int(r["false_accept"]) for r in sub_nc)
        ac_nc = sum(int(r.get("ask_confirm_non_cmd", 0)) for r in sub_all_nc)
        return {
            "wrong_n": wrong, "wrong": fmt_pct(wrong, len(sub_cmd)),
            "direct": fmt_pct(direct, len(sub_cmd)),
            "direct_or_yes": fmt_pct(direct + recov, len(sub_cmd)),
            "fa": fmt_pct(fa, len(sub_nc)),
            "ac_nc": fmt_pct(ac_nc, len(sub_all_nc)),
        }

    q_cmd = [r for r in rows if r["source"] == "clean" and r["kind"] in cmd_k]
    q_nc = [r for r in rows if r["source"] == "clean" and r["kind"] in nc_k]
    a_cmd = [r for r in rows if r["kind"] in cmd_k]
    a_nc = [r for r in rows if r["kind"] in nc_k]
    a_all_nc = [r for r in rows if r["kind"] in all_nc_k]
    return calc(q_cmd, q_nc, q_nc), calc(a_cmd, a_nc, a_all_nc)


def _side_table(r2_q, r3_q, r2_a, r3_a):
    return "\n".join([
        "| Metric | Run 2 quiet | Run 3 quiet | Run 2 all SNR / broadcast | Run 3 all SNR / broadcast |",
        "| --- | --- | --- | --- | --- |",
        f"| Wrong commands executed | {r2_q['wrong']} | {r3_q['wrong']} | {r2_a['wrong']} | {r3_a['wrong']} |",
        f"| Commands run directly | {r2_q['direct']} | {r3_q['direct']} | {r2_a['direct']} | {r3_a['direct']} |",
        f"| Run directly or after yes | {r2_q['direct_or_yes']} | {r3_q['direct_or_yes']} | {r2_a['direct_or_yes']} | {r3_a['direct_or_yes']} |",
        f"| Non-command false accepts (normal + near) | {r2_q['fa']} | {r3_q['fa']} | {r2_a['fa']} | {r3_a['fa']} |",
        f"| Non-command clips that got ask_confirm | {r2_q['ac_nc']} | {r3_q['ac_nc']} | {r2_a['ac_nc']} | {r3_a['ac_nc']} |",
    ])


def run_validation_r3():
    cfg = settings()
    vcfg = read_json(cfg["paths"]["validation"])
    clean_rows, errors = check_manifest_audio(vcfg["paths"]["manifest"], vcfg["checks"])
    if errors:
        raise RuntimeError("manifest audio check failed")
    entries = load_clip_entries(clean_rows, vcfg)
    by_key = {(e["id"], e["source"], str(e["snr"])): e for e in entries}
    engine = Engine(read_json(cfg["paths"]["model"]))
    primary = vcfg["primary_model"]
    r3_rows = []
    for ar in read_csv(vcfg["paths"]["asr_csv"]):
        if ar["model"] != primary:
            continue
        item = by_key[(ar["id"], ar["source"], str(ar["snr"]))]
        ev = {**item, "model": primary, "mode": ar["mode"], "asr_text": ar["asr_text"],
              "decode_ms": float(ar["decode_ms"]), "rtf": float(ar["rtf"]),
              **eval_clip(engine, item, ar["asr_text"])}
        r3_rows.append(ev)
    write_csv(vcfg["paths"]["r3_csv"], r3_rows, VAL_COLS)
    r2_all = read_csv(vcfg["paths"]["report_csv"])
    r2_vad = [r for r in r2_all if r["model"] == primary and r["mode"] == "vad"]
    r3_vad = [r for r in r3_rows if r["mode"] == "vad"]
    r2_q, r2_a = _summary_pair(r2_vad, vcfg)
    r3_q, r3_a = _summary_pair(r3_vad, vcfg)
    reverted = False
    if r3_q["wrong_n"] > 0:
        shutil.copyfile(path(vcfg["paths"]["r2_model_bak"]), path(cfg["paths"]["model"]))
        shutil.copyfile(path(vcfg["paths"]["r2_golden_bak"]), path(cfg["paths"]["golden"]))
        reverted = True
    final_sha = sha256_file(path(cfg["paths"]["model"]))
    banner = (
        f"ALERT: wrong commands executed in quiet = {r3_q['wrong']} (> 0); restored run 2 model files."
        if reverted else
        f"PASS: wrong commands executed in quiet = {r3_q['wrong']}; kept run 3 model."
    )
    md = "\n".join([
        "# Validation Report S01 Run 3 (one speaker)", "",
        banner, "",
        f"one speaker (S01), x86 laptop ({cpu_name()}), Omnilingual {primary}, Silero VAD pad {vcfg['vad']['pad_ms']} ms.",
        f"- Date: {date.today().isoformat()}",
        f"- Command: `python -m voice_intents validate-r3`",
        f"- Final `build/model.json` SHA256: `{final_sha}`",
        f"- Broadcast clips: 60, DEMAND noise mixes: 520, clean S01: 130", "",
        "## Run 2 vs Run 3 (v1, VAD trimmed pad 300 ms)", "",
        _side_table(r2_q, r3_q, r2_a, r3_a), "",
        "- Multi-speaker generalization: not verified",
        "- Phone latency on r3 model: not verified",
    ]) + "\n"
    write_text(vcfg["paths"]["r3_md"], md)
    return reverted, final_sha
