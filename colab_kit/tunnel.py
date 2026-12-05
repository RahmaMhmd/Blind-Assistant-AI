import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path


def fetch_binary(cfg: dict, folder: Path) -> Path:
    target = folder / cfg["binary"]
    if not target.exists():
        urllib.request.urlretrieve(cfg["download_url"], target)
        os.chmod(target, 0o755)
    return target


def find_url(text: str, pattern: str) -> str | None:
    found = re.search(pattern, text)
    return found.group(0) if found else None


def open_tunnel(cfg: dict, binary: Path, port: int, log_path: Path) -> tuple[subprocess.Popen, str]:
    log = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen([str(binary), "tunnel", "--url", f"http://localhost:{port}"],
                               stdout=log, stderr=subprocess.STDOUT)
    deadline = time.time() + cfg["wait_seconds"]
    while time.time() < deadline:
        url = find_url(log_path.read_text(encoding="utf-8"), cfg["url_pattern"])
        if url:
            return process, url
        time.sleep(1)
    process.terminate()
    raise TimeoutError("the tunnel did not give a public address")
