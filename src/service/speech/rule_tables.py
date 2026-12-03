import csv
from pathlib import Path


def read_rows(path: str | Path, columns: tuple[str, ...]) -> list[dict]:
    """read a team table and check it has the needed columns"""
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in columns if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"table {Path(path).name} lacks columns {missing}")
        return [
            {key: (value or "").strip() for key, value in row.items()}
            for row in reader
        ]


def padded(text: str) -> str:
    return f" {text} "
