import os
import subprocess
from collections.abc import Sequence

from .panel import Panel


def run(command: Sequence[str], panel: Panel, step: str, cwd=None, env=None) -> int:
    panel.step(step)
    process = subprocess.Popen(
        list(command), cwd=cwd, env={**os.environ, **(env or {})},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    for line in process.stdout:
        panel.log(line)
    code = process.wait()
    if code:
        raise RuntimeError(f"{step} failed with code {code}")
    return code


def run_all(steps: Sequence[tuple[str, Sequence[str]]], panel: Panel, cwd=None) -> None:
    for index, (name, command) in enumerate(steps):
        panel.step(name, 100 * index / len(steps))
        run(command, panel, name, cwd=cwd)
