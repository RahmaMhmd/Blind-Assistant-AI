from pathlib import Path

from tools.phase3_common import read_rows

REQUIRED = ("file", "intent", "condition")


def load_cases(sheet: str, audio_root: str, intents: list[str] | None = None) -> list[dict]:
    rows = read_rows(sheet)
    missing = [name for name in REQUIRED if rows and name not in rows[0]]
    if missing:
        raise ValueError(f"sheet has no column {missing}")
    root = Path(audio_root)
    chosen = [r for r in rows if not intents or r["intent"] in intents]
    return [{**row, "path": root / row["file"]} for row in chosen if (root / row["file"]).exists()]
