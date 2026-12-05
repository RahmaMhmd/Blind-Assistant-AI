import argparse
import sys
from collections import defaultdict

from src.evaluation.normalization import get_normalizer
from tools.phase3_common import expected_intents, load_config, read_rows, write_rows


def to_training(row, cfg):
    writer = row.get("writer_id", "")
    return {
        "text": (row.get("text") or "").strip(),
        "intent": row["intent"],
        "speaker_id": row.get("speaker_id") or writer,
        "source": row.get("source") or cfg["export_source"],
        "written_by": row.get("written_by") or writer,
    }


def header_problems(header, cfg):
    if any(set(columns) <= header for columns in cfg["columns"].values()):
        return []
    return [f"columns match no known layout: {sorted(header)}"]


def text_problems(items, normalize):
    empty = sum(1 for item in items if not item["text"])
    problems = [f"{empty} empty text cells"] if empty else []
    seen = {}
    for item in items:
        key = normalize(item["text"])
        if key and key in seen:
            problems.append(f"duplicate after normalization: {item['text']!r} ({seen[key]} and {item['intent']})")
        if key:
            seen.setdefault(key, item["intent"])
    return problems


def count_problems(items, cfg):
    groups = defaultdict(list)
    for item in items:
        if item["text"]:
            groups[item["intent"]].append(item)
    problems = [f"unknown label: {label}" for label in groups if label not in expected_intents(cfg)]
    for intent in expected_intents(cfg):
        group = groups[intent]
        need = cfg["min_unknown"] if intent == cfg["reject_intent"] else cfg["min_per_intent"]
        writers = {item["speaker_id"] for item in group}
        print(f"{intent}: {len(group)} sentences, {len(writers)} writers")
        if len(group) < need:
            problems.append(f"{intent}: {len(group)} sentences, need {need}")
        if len(writers) < cfg["min_writers_per_intent"]:
            problems.append(f"{intent}: {len(writers)} writers, need {cfg['min_writers_per_intent']}")
    return problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--export")
    args = parser.parse_args()
    cfg = load_config()
    rows = [r for r in read_rows(args.path) if r.get("source") != cfg["example_label"]]
    problems = header_problems(set(rows[0]), cfg) if rows else ["no rows"]
    if not problems:
        items = [to_training(row, cfg) for row in rows]
        problems = text_problems(items, get_normalizer()) + count_problems(items, cfg)
        if args.export and not problems:
            write_rows(args.export, cfg["columns"]["training"], items)
    print("\n".join(problems) or "OK")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
