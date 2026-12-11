import csv
import platform
from pathlib import Path
from . import constants as c
from .asr_runner import OmnilingualAsr, SileroVad, check_manifest_audio, read_pcm16, sha256_file
from .engine import Engine
from .files import path, read_json, settings, write_csv, write_text
from .val_compare import load_baseline_rows
from .val_metrics import eval_clip
from .val_report import build_report

ASR_COLS = ["id", "source", "snr", "model", "mode", "asr_text", "decode_ms", "rtf"]
VAL_COLS = [
    "id", "source", "snr", "kind", "model", "mode", "expected_text", "expected_intent",
    "asr_text", "decode_ms", "rtf", "status", "reason", "pred_intent", "score", "margin",
    "accepted_correct", "asked_repeat", "asked_confirm", "ask_confirm_correct",
    "ask_confirm_non_cmd", "accepted_wrong", "argmax_correct", "wrong_executed", "false_accept",
]


def load_clip_entries(clean_rows, vcfg):
    manifest_dir = path(vcfg["paths"]["manifest"]).parent
    by_wav = {r["wav_file"]: r for r in clean_rows}
    entries = [{**r, "source": "clean", "snr": "clean", "wav_path": manifest_dir / r["wav_file"]} for r in clean_rows]
    nm_path = Path(vcfg["paths"]["noise_manifest"])
    if nm_path.exists():
        ndir = Path(vcfg["paths"]["noise_dir"])
        with nm_path.open(encoding="utf-8-sig", newline="") as handle:
            for nr in csv.DictReader(handle):
                base = by_wav.get(nr["source_clip"])
                if base and (ndir / nr["id"]).exists():
                    entries.append({**base, "source": f"noise_{nr['noise_corpus']}", "snr": nr["snr_db"], "wav_path": ndir / nr["id"]})
    bdir = Path(vcfg["paths"]["broadcast_dir"])
    if bdir.exists():
        for wp in sorted(bdir.glob("*.wav")):
            entries.append({
                "id": wp.stem, "expected_text": "", "expected_intent": c.OUT_OF_SCOPE,
                "speaker_id": "broadcast", "condition": "broadcast", "device": "broadcast",
                "wav_file": wp.name, "kind": "broadcast", "source": "broadcast", "snr": "broadcast", "wav_path": wp,
            })
    return entries


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        return platform.processor() or "unknown"
    return platform.processor() or "unknown"


def run_validation(command_text="python -m voice_intents validate"):
    cfg = settings()
    vcfg = read_json(cfg["paths"]["validation"])
    clean_rows, errors = check_manifest_audio(vcfg["paths"]["manifest"], vcfg["checks"])
    if errors:
        raise RuntimeError("manifest audio check failed: " + "; ".join(errors[:5]))
    entries = load_clip_entries(clean_rows, vcfg)
    model = read_json(cfg["paths"]["model"])
    engine = Engine(model)
    ub_rows = [{**r, "source": "clean", "snr": "clean", "decode_ms": 0.0, "rtf": 0.0, **eval_clip(engine, r, r["expected_text"])}
               for r in clean_rows]
    vad, sr = SileroVad(vcfg["paths"]["silero_vad"], vcfg["vad"]), int(vcfg["asr"]["sample_rate"])
    audio_cache = [(it, raw, vad.trim(raw, sr)) for it in entries for raw, _, _ in [read_pcm16(it["wav_path"])]]
    asr_rows, val_rows, results_by_model, asr_hashes = [], [], {}, {}
    active = vcfg.get("active_models", list(vcfg["models"]))
    for mname in active:
        mcfg = vcfg["models"][mname]
        if not (Path(mcfg["dir"]) / mcfg["model"]).exists():
            continue
        asr = OmnilingualAsr(mcfg, vcfg["asr"])
        asr_hashes[mname] = sha256_file(asr.model_path)
        results_by_model[mname] = {"raw": [], "vad": []}
        for idx, (item, raw_wav, vad_wav) in enumerate(audio_cache, 1):
            for mode, wav in (("raw", raw_wav), ("vad", vad_wav)):
                text, ms, rtf = asr.transcribe(wav)
                asr_rows.append({"id": item["id"], "source": item["source"], "snr": item["snr"], "model": mname, "mode": mode, "asr_text": text, "decode_ms": ms, "rtf": rtf})
                ev = {**item, "model": mname, "mode": mode, "asr_text": text, "decode_ms": ms, "rtf": rtf, **eval_clip(engine, item, text)}
                results_by_model[mname][mode].append(ev)
                val_rows.append(ev)
            if idx % 100 == 0 or idx == len(audio_cache):
                print(f"{mname}: {idx}/{len(audio_cache)}", flush=True)
    primary = vcfg["primary_model"]
    baseline = {m: load_baseline_rows(vcfg, primary, m) for m in ("raw", "vad")}
    write_csv(vcfg["paths"]["asr_csv"], asr_rows, ASR_COLS)
    write_csv(vcfg["paths"]["report_csv"], val_rows, VAL_COLS)
    corpora = sorted({e["source"].replace("noise_", "") for e in entries if e["source"].startswith("noise_")})
    meta = {
        "cpu": cpu_name(), "command": command_text,
        "noise_note": f"corpora={','.join(corpora) or 'none'} mixed_clips={sum(1 for e in entries if e['source'].startswith('noise_'))}",
        "broadcast_note": f"{sum(1 for e in entries if e['kind']=='broadcast')} clips from broadcast_dir",
        "hashes": {"intent_model": sha256_file(path(cfg["paths"]["model"])),
                   "manifest": sha256_file(path(vcfg["paths"]["manifest"])), "asr_models": asr_hashes},
    }
    write_text(vcfg["paths"]["report_md"], build_report(meta, ub_rows, results_by_model, baseline, vcfg))
    return len(entries), list(results_by_model)
