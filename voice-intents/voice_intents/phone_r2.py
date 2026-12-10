from datetime import date
import numpy as np
from .asr_runner import SileroVad, read_pcm16
from .audio import save_wav
from .engine import Engine
from .files import path, read_csv, read_json, settings, write_text
from .phone_eval import evaluate_phone_batch, text_diffs, timing_stats
from .val_metrics import fmt_pct


def export_trimmed_wavs():
    cfg = settings()
    vcfg, pcfg = read_json(cfg["paths"]["validation"]), read_json(cfg["paths"]["phone_validation"])
    mpath, out_dir = path(pcfg["paths"]["manifest"]), path(pcfg["paths"]["trimmed_wavs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    vad = SileroVad(vcfg["paths"]["silero_vad"], vcfg["vad"])
    sr, ch = int(vcfg["asr"]["sample_rate"]), int(vcfg["checks"]["channels"])
    rows = read_csv(pcfg["paths"]["manifest"])
    for r in rows:
        raw, _, _ = read_pcm16(mpath.parent / r["wav_file"])
        trimmed = vad.trim(raw, sr)
        if len(trimmed) == 0:
            trimmed = raw
        save_wav(out_dir / r["wav_file"], np.clip(np.round(trimmed * 32768.0), -32768, 32767).astype(np.int16), sr, ch)
    return len(rows), str(out_dir)


def _metrics_row(rows, lap_map, norm, vcfg):
    cmd = [r for r in rows if r["kind"] in set(vcfg["kinds"]["command"])]
    nc = [r for r in rows if r["kind"] in set(vcfg["kinds"]["reopen_non_command"])]
    wrong = sum(int(r["wrong_executed"]) for r in cmd)
    direct = sum(int(r["accepted_correct"]) for r in cmd)
    recov = sum(int(r.get("ask_confirm_correct", 0)) for r in cmd)
    fa = sum(int(r["false_accept"]) for r in nc)
    raw_d, norm_d, _ = text_diffs(rows, lap_map, norm, 1)
    return {
        "wrong": fmt_pct(wrong, len(cmd)), "direct": fmt_pct(direct, len(cmd)),
        "direct_or_yes": fmt_pct(direct + recov, len(cmd)), "fa": fmt_pct(fa, len(nc)),
        "diff_norm": f"{norm_d}/{len(rows)}", "diff_raw": f"{raw_d}/{len(rows)}", "norm_d": norm_d,
    }


def _focus_info(rows, clip_id):
    for r in rows:
        if r["id"] == clip_id:
            return f"`{r['asr_text']}` -> `{r['status']}` ({r['pred_intent']}, score={r['score']})"
    return "not verified"


def run_phone_r2_report():
    cfg = settings()
    vcfg, pcfg = read_json(cfg["paths"]["validation"]), read_json(cfg["paths"]["phone_validation"])
    engine = Engine(read_json(cfg["paths"]["model"]))
    by_id = {r["id"]: r for r in read_csv(pcfg["paths"]["manifest"])}
    lap_rows = [r for r in read_csv(pcfg["paths"]["laptop_r2_csv"])
                if r["source"] == "clean" and r["model"] == vcfg["primary_model"] and r["mode"] == "vad"]
    lap_map = {r["id"]: r["asr_text"] for r in lap_rows}
    t2_rows = evaluate_phone_batch(engine, by_id, pcfg["paths"]["phone_t2_csv"])
    trim_rows = evaluate_phone_batch(engine, by_id, pcfg["paths"]["phone_trim_csv"])
    ms01_rows = evaluate_phone_batch(engine, by_id, pcfg["paths"]["phone_trim_ms01_csv"])
    same_rows = evaluate_phone_batch(engine, by_id, pcfg["paths"]["phone_same_csv"])
    m_lap, m_t2 = _metrics_row(lap_rows, lap_map, engine.normalizer, vcfg), _metrics_row(t2_rows, lap_map, engine.normalizer, vcfg)
    m_trim, m_ms01 = _metrics_row(trim_rows, lap_map, engine.normalizer, vcfg), _metrics_row(ms01_rows, lap_map, engine.normalizer, vcfg)
    m_same = _metrics_row(same_rows, lap_map, engine.normalizer, vcfg)
    fid, short_s, min_sp = pcfg["limits"]["focus_clip_id"], pcfg["limits"]["short_clip_max_s"], pcfg["trim_min_speech"]
    st_s0, st_a0 = timing_stats(trim_rows, short_s), timing_stats(trim_rows)
    st_s1, st_a1 = timing_stats(ms01_rows, short_s), timing_stats(ms01_rows)
    vad_delta = m_t2["norm_d"] - m_same["norm_d"]
    lines = [
        "# Phone Validation Report S01 Run 2 (one speaker)", "",
        f"one speaker (S01), Xiaomi 2410FPCC5G release APK, {pcfg['threads']} threads only, Omnilingual v1.",
        f"Date: {date.today().isoformat()}", "",
        "## Comparison table (quiet, 130 clips)", "",
        f"| Metric | Laptop r2 | Phone first run (2t) | Phone trim default (2t) | Phone trim {min_sp}s (2t) | Phone same-samples (2t) |",
        "| --- | --- | --- | --- | --- | --- |",
        f"| Wrong commands executed | {m_lap['wrong']} | {m_t2['wrong']} | {m_trim['wrong']} | {m_ms01['wrong']} | {m_same['wrong']} |",
        f"| Commands run directly | {m_lap['direct']} | {m_t2['direct']} | {m_trim['direct']} | {m_ms01['direct']} | {m_same['direct']} |",
        f"| Run directly or after yes | {m_lap['direct_or_yes']} | {m_t2['direct_or_yes']} | {m_trim['direct_or_yes']} | {m_ms01['direct_or_yes']} | {m_same['direct_or_yes']} |",
        f"| Non-command false accepts | {m_lap['fa']} | {m_t2['fa']} | {m_trim['fa']} | {m_ms01['fa']} | {m_same['fa']} |",
        f"| Texts differing from laptop (normalized) | 0/130 | {m_t2['diff_norm']} | {m_trim['diff_norm']} | {m_ms01['diff_norm']} | {m_same['diff_norm']} |",
        f"| Texts differing from laptop (raw) | 0/130 | {m_t2['diff_raw']} | {m_trim['diff_raw']} | {m_ms01['diff_raw']} | {m_same['diff_raw']} |",
        "", f"## Clip {fid} text and decision", "",
        f"- Laptop r2 (VAD): {_focus_info(lap_rows, fid)}",
        f"- Phone first run (2t): {_focus_info(t2_rows, fid)}",
        f"- Phone trim default (2t): {_focus_info(trim_rows, fid)}",
        f"- Phone trim {min_sp}s (2t): {_focus_info(ms01_rows, fid)}",
        f"- Phone same-samples (2t): {_focus_info(same_rows, fid)}",
        "", "## Trim mode latency (2 threads)", "",
        "| Mode | Slice | Clips | Total median ms | Total p95 ms | Decode median ms | Decode p95 ms | Median RTF |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        f"| trim default | Short (< {short_s}s) | {st_s0['n']} | {st_s0['tot_med']} | {st_s0['tot_p95']} | {st_s0['dec_med']} | {st_s0['dec_p95']} | {st_s0['rtf_med']} |",
        f"| trim default | All clips | {st_a0['n']} | {st_a0['tot_med']} | {st_a0['tot_p95']} | {st_a0['dec_med']} | {st_a0['dec_p95']} | {st_a0['rtf_med']} |",
        f"| trim {min_sp}s | Short (< {short_s}s) | {st_s1['n']} | {st_s1['tot_med']} | {st_s1['tot_p95']} | {st_s1['dec_med']} | {st_s1['dec_p95']} | {st_s1['rtf_med']} |",
        f"| trim {min_sp}s | All clips | {st_a1['n']} | {st_a1['tot_med']} | {st_a1['tot_p95']} | {st_a1['dec_med']} | {st_a1['dec_p95']} | {st_a1['rtf_med']} |",
        "", "## Cause of text difference", "",
        f"On identical input samples (no VAD on either side), {m_same['norm_d']}/130 normalized texts still differ due to ARM versus x86 arithmetic alone, while the remaining {vad_delta}/130 difference in the first phone run came from the VAD (trim {min_sp}s reduces total difference to {m_ms01['norm_d']}/130).",
    ]
    write_text(pcfg["paths"]["report_r2_md"], "\n".join(lines) + "\n")
    return m_ms01["norm_d"], m_same["norm_d"]
