import shutil
import subprocess
import sys
from pathlib import Path

from .panel import Panel
from .settings import load_settings
from .shell import run_all


def find_root(base: Path = Path("work")) -> Path:
    found = sorted(base.glob("*/src"))
    if not found:
        raise FileNotFoundError(f"no repo folder with src inside {base}")
    return found[0].parent.resolve()


def install_commands(cfg: dict, root: Path) -> list[tuple[str, list[str]]]:
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    steps = [(f"install {name}", pip + ["-r", str(root / name)]) for name in cfg["requirements"]]
    return steps + [("install extra packages", pip + cfg["extra_packages"])]


def install(panel: Panel, root: Path) -> None:
    run_all(install_commands(load_settings(), root), panel, cwd=root)


def gpu_name() -> str:
    if not shutil.which("nvidia-smi"):
        return "no gpu found"
    query = ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
    out = subprocess.run(query, capture_output=True, text=True)
    return out.stdout.strip() or "no gpu found"
