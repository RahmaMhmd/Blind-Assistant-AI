import sys
from pathlib import Path

from tools.phase3_common import expected_intents, load_config, read_rows, write_rows


def hints_for(command, cfg):
    if command["intent"] == cfg["reject_intent"]:
        return cfg["hints"]["reject"]
    key = "plain" if command["needs_slot"] == "no" else "slot"
    return cfg["hints"][key]


def rows_for(command, cfg):
    sheet = cfg["sheet"]
    reject = command["intent"] == cfg["reject_intent"]
    count = sheet["unknown_rows_per_writer" if reject else "rows_per_writer"]
    hints = hints_for(command, cfg)
    return [
        {"intent": command["intent"], "slot_hint": hints[index % len(hints)], "writer_id": writer, "kws_core": "", "text": ""}
        for writer in sheet["writers"]
        for index in range(count)
    ]


def main():
    cfg = load_config()
    target = Path(cfg["paths"]["sheet"])
    if target.exists():
        sys.exit(f"{target} exists, refusing to overwrite")
    wanted = set(expected_intents(cfg))
    commands = [c for c in read_rows(cfg["paths"]["commands"]) if c["intent"] in wanted]
    rows = [row for command in commands for row in rows_for(command, cfg)]
    write_rows(target, cfg["sheet"]["columns"], rows)
    print(f"{len(rows)} rows written to {target}")


if __name__ == "__main__":
    main()
