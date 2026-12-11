import json
import shutil
from pathlib import Path


def save_run(name: str, folder: str) -> None:
    from google.colab import _message, files

    notebook = _message.blocking_request("get_ipynb", timeout_sec=120)["ipynb"]
    Path(f"{name}.ipynb").write_text(json.dumps(notebook, ensure_ascii=False), encoding="utf-8")
    shutil.make_archive(name, "zip", folder)
    files.download(f"{name}.ipynb")
    files.download(f"{name}.zip")
