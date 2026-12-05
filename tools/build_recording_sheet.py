# Old defaults: 5 speakers (S01..S05, 2 locked_test S04..S05),
# 3 phrasings_per_command, 5 conditions (including phone_in_hand), 3 takes,
# 1 negative take, no wake rows -> 420 rows/speaker (2100 total).
import argparse
import sys
from pathlib import Path

from tools.phase3_common import expected_intents, load_audio_config, load_config, read_rows, write_rows

TRUTHY = frozenset({"1", "true", "yes"})


def _is_kws_core(row):
    return (row.get("kws_core") or "").strip().lower() in TRUTHY


def pick_phrasings(rows, intent, count):
    canonical = [
        r for r in sorted(rows, key=lambda r: (r["writer_id"], r["text"]))
        if r["intent"] == intent and r["text"].strip() and _is_kws_core(r)
    ]
    chosen = canonical[:1]
    seen_ids = {id(r) for r in chosen}
    by_writer = {}
    for row in sorted(rows, key=lambda r: (r["writer_id"], r["text"])):
        if id(row) not in seen_ids and row["intent"] == intent and row["text"].strip():
            by_writer.setdefault(row["writer_id"], []).append(row)
    ordered = [group.pop(0) for _ in range(count) for group in by_writer.values() if group]
    return (chosen + ordered)[:count]


def _make_row(rec, split_of, speaker, intent, phrase, text, kws_core, condition, take):
    name = f"{speaker}_{phrase}_{condition}_t{take}.wav"
    values = {
        "file": name,
        "speaker": speaker,
        "split": split_of(speaker),
        "intent": intent,
        "phrase_id": phrase,
        "text": text,
        "kws_core": kws_core,
        "condition": condition,
        "take": take,
        "recorded": "",
        "reviewed_by": "",
    }
    return {col: values[col] for col in rec["columns"]}


def build(rows, cfg, rec):
    reject = cfg["reject_intent"]
    split_of = lambda s: "locked_test" if s in rec["locked_test_speakers"] else "dev_train"
    result = []

    for intent in expected_intents(cfg):
        pool = [r for r in rows if intent != reject or r.get("slot_hint") == rec["negative_hint"]]
        takes = rec["negative_takes"] if intent == reject else rec["takes"]
        for number, row in enumerate(pick_phrasings(pool, intent, rec["phrasings_per_command"]), 1):
            kws_core = "yes" if intent != reject and (number == 1 or _is_kws_core(row)) else "no"
            for speaker in rec["speakers"]:
                for condition in rec["conditions"]:
                    for take in range(1, takes + 1):
                        result.append(
                            _make_row(rec, split_of, speaker, intent, f"{intent}-p{number}", row["text"], kws_core, condition, take)
                        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sheet")
    cfg, rec = load_config(), load_audio_config()["recording"]
    target = Path(rec["output"])
    if target.exists():
        sys.exit(f"{target} exists, refusing to overwrite")
    rows = build(read_rows(parser.parse_args().sheet), cfg, rec)
    write_rows(target, rec["columns"], rows)
    print(f"{len(rows)} recordings listed in {target}")


if __name__ == "__main__":
    main()
