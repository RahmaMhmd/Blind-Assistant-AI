"""Reads Agent A's recording sheet. The test split is locked: it is only returned with allow_test=True."""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from src.training.kws_features import SR

COLUMNS = ("file", "speaker", "split", "intent", "phrase_id", "text",
           "kws_core", "condition", "take")
BACKGROUND = "_BACKGROUND_"
WAKE = "WAKE_WORD"
TEST = "test"
TEST_SPLITS = frozenset({"test", "locked_test"})
TRAIN_SPLITS = frozenset({"train", "dev_train"})


class LockedTestError(RuntimeError):
    pass


@dataclass(frozen=True)
class Row:
    file: str
    speaker: str
    split: str
    intent: str
    phrase_id: str
    text: str
    kws_core: bool
    condition: str
    take: str


def truthy(v: str) -> bool:
    return str(v).strip().lower() in {"1", "true", "yes", "y", "t"}


def read_sheet(path: str | Path) -> list[Row]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"sheet is missing columns: {missing}")
        rows = [Row(**{c: (truthy(r[c]) if c == "kws_core" else r[c].strip()) for c in COLUMNS})
                for r in reader]
    files = [r.file for r in rows]
    if len(files) != len(set(files)):
        raise ValueError("duplicate file entries in sheet")
    return rows


def labels_from_rows(rows: list[Row]) -> list[str]:
    core = sorted({r.intent for r in rows if r.kws_core})
    if not core:
        raise ValueError("no rows with kws_core true; pass labels explicitly")
    return [BACKGROUND] + core


def label_of(row: Row, labels: list[str]) -> str:
    return row.intent if row.intent in labels else BACKGROUND


def select(rows: list[Row], split: str, allow_test: bool = False) -> list[Row]:
    if split in TEST_SPLITS and not allow_test:
        raise LockedTestError("test split is locked; use the final evaluation with allow_test")
    if split in TEST_SPLITS:
        return [r for r in rows if r.split in TEST_SPLITS]
    if split in TRAIN_SPLITS:
        return [r for r in rows if r.split in TRAIN_SPLITS]
    return [r for r in rows if r.split == split]


def trainable(rows: list[Row]) -> list[Row]:
    return [r for r in rows if r.split not in TEST_SPLITS]


def loso_folds(rows: list[Row]):
    """Leave-one-speaker-out over non-test speakers. Yields (speaker, train_rows, dev_rows)."""
    pool = trainable(rows)
    speakers = sorted({r.speaker for r in pool})
    if len(speakers) < 2:
        raise ValueError("leave-one-speaker-out needs at least 2 non-test speakers")
    for s in speakers:
        yield s, [r for r in pool if r.speaker != s], [r for r in pool if r.speaker == s]


def read_negative_splits(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def select_negatives(rows: list[dict], split: str, allow_test: bool = False) -> list[dict]:
    if split in TEST_SPLITS and not allow_test:
        raise LockedTestError("negative test split is locked; pass allow_test=True with --final")
    return [r for r in rows if r["split"] == split]


def build_seed_negative_splits(
    manifest_path: str | Path,
    lock_path: str | Path,
    audio_dir: str | Path,
    out_csv: str | Path,
    dev_groups: int = 15,
) -> dict:
    """Split seed negatives into group-disjoint train, dev, and locked test CSV."""
    import json
    from tools.audio_io import duration_seconds

    lock = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    locked_files = set(lock["entries"])
    with open(manifest_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    test_groups = {r["group"] for r in rows if r["file"] in locked_files}
    non_test_groups = sorted({r["group"] for r in rows if r["group"] not in test_groups})
    if len(non_test_groups) <= dev_groups:
        raise ValueError("not enough non-test groups to split train and dev")
    dev_set = set(non_test_groups[-dev_groups:])

    out_rows = []
    totals = {"train": [0, 0.0], "dev": [0, 0.0], "test": [0, 0.0]}
    for r in rows:
        grp = r["group"]
        split = "test" if grp in test_groups else ("dev" if grp in dev_set else "train")
        dur = duration_seconds(Path(audio_dir) / r["file"])
        out_rows.append({"file": r["file"], "group": grp, "split": split, "duration_s": f"{dur:.3f}"})
        totals[split][0] += 1
        totals[split][1] += dur

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "group", "split", "duration_s"])
        w.writeheader()
        w.writerows(out_rows)
    return {sp: {"files": c, "seconds": round(s, 2), "hours": round(s / 3600.0, 4)} for sp, (c, s) in totals.items()}


def read_negative_splits(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def select_negatives(neg_rows: list[dict], split: str, allow_test: bool = False) -> list[dict]:
    if split in TEST_SPLITS and not allow_test:
        raise LockedTestError("negative test split is locked; pass allow_test=True with --final")
    return [r for r in neg_rows if r["split"] == split]


def split_seed_negatives(
    manifest_path: str | Path,
    lock_path: str | Path,
    audio_root: str | Path,
    out_csv: str | Path,
    dev_groups: int = 17,
    seed: int = 42,
) -> dict:
    """Split seed negatives into disjoint group-level train, dev, and locked test parts."""
    import json
    from tools.audio_io import duration_seconds

    with open(manifest_path, newline="", encoding="utf-8") as fh:
        manifest_rows = list(csv.DictReader(fh))
    lock_data = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    locked_test_files = set(lock_data["entries"]["test"])
    locked_test_groups = {r["group"] for r in manifest_rows if r["file"] in locked_test_files}
    non_test_groups = sorted({r["group"] for r in manifest_rows} - locked_test_groups)

    rng = np.random.default_rng(seed)
    shuffled = list(non_test_groups)
    rng.shuffle(shuffled)
    dev_group_set = set(shuffled[:dev_groups])

    root = Path(audio_root)
    out_rows = []
    totals = {"train": [0, 0.0], "dev": [0, 0.0], "test": [0, 0.0]}
    for r in manifest_rows:
        g = r["group"]
        split = "test" if g in locked_test_groups else ("dev" if g in dev_group_set else "train")
        dur = round(duration_seconds(root / r["file"]), 4)
        out_rows.append({"file": r["file"], "group": g, "split": split, "duration_s": dur})
        totals[split][0] += 1
        totals[split][1] += dur

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "group", "split", "duration_s"])
        w.writeheader()
        w.writerows(out_rows)
    return {k: {"clips": v[0], "hours": round(v[1] / 3600.0, 4)} for k, v in totals.items()}


def read_wav(path: str | Path) -> np.ndarray:
    rate, data = wavfile.read(path)
    x = data.astype(np.float32)
    if data.dtype == np.int16:
        x /= 32768.0
    elif data.dtype == np.int32:
        x /= 2147483648.0
    elif data.dtype == np.uint8:
        x = (x - 128.0) / 128.0
    if x.ndim == 2:
        x = x.mean(axis=1)
    if rate != SR:
        g = np.gcd(rate, SR)
        x = resample_poly(x, SR // g, rate // g).astype(np.float32)
    return x
