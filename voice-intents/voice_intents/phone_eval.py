from difflib import SequenceMatcher
import numpy as np
from .engine import Engine
from .files import path, read_csv, read_json, settings, write_csv, write_text
from .phone_report import render_phone_report
from .val_metrics import eval_clip

EVAL_COLS = [
    "id", "threads", "kind", "expected_text", "expected_intent", "asr_text",
    "audio_seconds", "vad_ms", "decode_ms", "total_ms", "rtf", "rss_mb",
    "battery_pct", "battery_temp_c", "status", "reason", "pred_intent",
    "score", "margin", "accepted_correct", "asked_confirm", "ask_confirm_correct",
    "ask_confirm_non_cmd", "asked_repeat", "accepted_wrong", "argmax_correct",
    "wrong_executed", "false_accept",
]


def timing_stats(rows, max_seconds=None):
    sub = [r for r in rows if max_seconds is None or float(r["audio_seconds"]) < max_seconds]
    if not sub:
        return {"n": 0, "dec_med": 0.0, "dec_p95": 0.0, "tot_med": 0.0, "tot_p95": 0.0, "rtf_med": 0.0, "rtf_p95": 0.0}
    dec = [float(r["decode_ms"]) for r in sub]
    tot = [float(r["total_ms"]) for r in sub]
    rtf = [float(r["rtf"]) for r in sub]
    return {
        "n": len(sub),
        "dec_med": round(float(np.median(dec)), 1), "dec_p95": round(float(np.percentile(dec, 95)), 1),
        "tot_med": round(float(np.median(tot)), 1), "tot_p95": round(float(np.percentile(tot, 95)), 1),
        "rtf_med": round(float(np.median(rtf)), 4), "rtf_p95": round(float(np.percentile(rtf, 95)), 4),
    }


def text_diffs(phone_rows, laptop_map, normalizer, limit):
    diffs = []
    norm_diff_count = 0
    for r in phone_rows:
        cid = r["id"]
        lap = laptop_map.get(cid, "")
        ph = r["asr_text"]
        if ph != lap:
            np_txt, nl_txt = normalizer(ph).text, normalizer(lap).text
            if np_txt != nl_txt:
                norm_diff_count += 1
            dist = 1.0 - SequenceMatcher(None, lap, ph).ratio()
            chr_delta = abs(len(ph) - len(lap))
            diffs.append({
                "id": cid, "expected": r["expected_text"], "laptop": lap, "phone": ph,
                "norm_same": np_txt == nl_txt, "dist": round(dist, 3), "delta": chr_delta,
            })
    diffs.sort(key=lambda x: (-x["dist"], -x["delta"], x["id"]))
    return len(diffs), norm_diff_count, diffs[:limit]


def evaluate_phone_batch(engine, manifest_by_id, phone_csv_rel):
    raw_rows = read_csv(phone_csv_rel)
    out = []
    for pr in raw_rows:
        base = manifest_by_id[pr["id"]]
        merged = {**base, **pr, "source": "clean", "snr": "clean"}
        ev = eval_clip(engine, merged, pr["asr_text"])
        out.append({**merged, **ev})
    return out


def run_phone_evaluation():
    cfg = settings()
    pcfg = read_json(cfg["paths"]["phone_validation"])
    vcfg = read_json(cfg["paths"]["validation"])
    model = read_json(cfg["paths"]["model"])
    engine = Engine(model)
    manifest_rows = read_csv(pcfg["paths"]["manifest"])
    by_id = {r["id"]: r for r in manifest_rows}
    lap_rows = [
        r for r in read_csv(pcfg["paths"]["laptop_r2_csv"])
        if r["source"] == "clean" and r["model"] == vcfg["primary_model"] and r["mode"] == "vad"
    ]
    lap_map = {r["id"]: r["asr_text"] for r in lap_rows}
    runs, all_eval = {}, []
    for key, csv_k, meta_k in (("t2", "phone_t2_csv", "phone_t2_meta"), ("t4", "phone_t4_csv", "phone_t4_meta")):
        if not path(pcfg["paths"][csv_k]).exists():
            continue
        ev_rows = evaluate_phone_batch(engine, by_id, pcfg["paths"][csv_k])
        meta = read_json(pcfg["paths"][meta_k]) if path(pcfg["paths"][meta_k]).exists() else {}
        runs[key] = {
            "rows": ev_rows, "meta": meta,
            "all_stats": timing_stats(ev_rows),
            "short_stats": timing_stats(ev_rows, pcfg["limits"]["short_clip_max_s"]),
            "diffs": text_diffs(ev_rows, lap_map, engine.normalizer, pcfg["limits"]["top_diffs"]),
        }
        all_eval.extend(ev_rows)
    dev = read_json(pcfg["paths"]["device_json"]) if path(pcfg["paths"]["device_json"]).exists() else {}
    write_csv(pcfg["paths"]["report_csv"], all_eval, EVAL_COLS)
    report = render_phone_report(dev, runs, lap_rows, pcfg, vcfg)
    write_text(pcfg["paths"]["report_md"], report)
    return list(runs)
