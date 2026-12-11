import zipfile
from pathlib import Path

from .data import find_csv

HERE = Path(__file__).parent


def find_all(roots: list[Path], pattern: str) -> list[Path]:
    found = []
    for root in roots:
        if root.is_dir():
            found += sorted(root.rglob(pattern))
    return found


def pick_questions(cfg: dict, cwd: Path) -> Path:
    data = cfg["data"]
    roots = [(cwd / root).resolve() for root in data["search_roots"]]
    zips = find_all(roots, data["zip_glob"])
    if zips:
        target = cwd / data["extract_dir"]
        zipfile.ZipFile(zips[0]).extractall(target)
        return find_csv(target, data["csv_name"])
    folders = [p for p in find_all(roots, data["zip_glob"].replace(".zip", "")) if p.is_dir()]
    found = [c for f in folders for c in f.rglob(data["csv_name"])]
    return found[0] if found else HERE / cfg["smoke_csv"]
