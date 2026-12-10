import csv
import random
from pathlib import Path
from .audio import check_clip, default_capture, save_wav
from .files import path, read_csv, settings


def load_recording_rows(cfg):
    rows = read_csv(cfg["paths"]["script"]) + read_csv(cfg["paths"]["near_command_script"])
    rng = random.Random(cfg["recording"]["shuffle_seed"])
    rng.shuffle(rows)
    return rows


def session_paths(cfg, speaker, condition):
    rec = cfg["recording"]
    base = Path(cfg["paths"]["recordings_dir"])
    if not base.is_absolute():
        base = path(base)
    session_dir = base / rec["session_dir_pattern"].format(speaker=speaker, condition=condition)
    return session_dir, session_dir / rec["manifest_name"]


def wav_name_for(cfg, speaker, condition, item_id):
    return cfg["recording"]["wav_name_pattern"].format(speaker=speaker, condition=condition, id=item_id)


def first_missing_index(rows, session_dir, cfg, speaker, condition):
    for index, row in enumerate(rows):
        if not (session_dir / wav_name_for(cfg, speaker, condition, row["id"])).exists():
            return index
    return len(rows)


def update_manifest(manifest_path, columns, row, speaker, condition, device, wav_name):
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
            for item in csv.DictReader(handle):
                existing[item["id"]] = item
    existing[row["id"]] = {
        "id": row["id"], "expected_text": row["text"], "expected_intent": row["intent"],
        "speaker_id": speaker, "condition": condition, "device": device,
        "wav_file": wav_name, "kind": row["kind"],
    }
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(existing.values())


def show_prompt(index, total, row, print_fn):
    print_fn("")
    print_fn(f"=== [{index + 1}/{total}] {row['id']} ===")
    print_fn("")
    print_fn(f"    {row['text']}")
    print_fn("")


def run_recording(speaker, condition, device, cfg=None, input_fn=input, print_fn=print, capture_fn=None):
    cfg = cfg or settings()
    rec = cfg["recording"]
    capture_fn = capture_fn or (lambda sr, ch, dt, inp: default_capture(sr, ch, dt, inp, rec["warmup_s"]))
    columns = list(cfg["manifest_columns"]) + [c for c in rec["extra_manifest_columns"] if c not in cfg["manifest_columns"]]
    rows = load_recording_rows(cfg)
    session_dir, manifest_path = session_paths(cfg, speaker, condition)
    index = first_missing_index(rows, session_dir, cfg, speaker, condition)
    stats = {"recorded": 0, "skipped": 0, "warnings": 0}
    while index < len(rows):
        row = rows[index]
        show_prompt(index, len(rows), row, print_fn)
        action = input_fn("[Enter] record | [r] redo last | [s] skip | [q] quit: ").strip().lower()
        if action == "q":
            break
        if action == "s":
            stats["skipped"] += 1
            index += 1
            continue
        if action == "r":
            if index > 0:
                index -= 1
            else:
                print_fn("Already at first line")
            continue
        samples = capture_fn(rec["sample_rate"], rec["channels"], rec["dtype"], input_fn)
        warnings = check_clip(samples, rec["sample_rate"], rec)
        if warnings:
            stats["warnings"] += len(warnings)
            print_fn("Warning: " + ", ".join(warnings))
            if input_fn("Redo this line? [r/Enter=keep]: ").strip().lower() == "r":
                continue
        wav_name = wav_name_for(cfg, speaker, condition, row["id"])
        save_wav(session_dir / wav_name, samples, rec["sample_rate"], rec["channels"])
        update_manifest(manifest_path, columns, row, speaker, condition, device, wav_name)
        stats["recorded"] += 1
        index += 1
    print_fn(f"Summary: recorded={stats['recorded']} skipped={stats['skipped']} warnings={stats['warnings']}")
    return stats
