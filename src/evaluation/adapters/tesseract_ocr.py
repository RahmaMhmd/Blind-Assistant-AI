from pathlib import Path
import shutil


class TesseractOcrAdapter:
    """Baseline OCR adapter wrapping local Tesseract CLI (`tesseract`)."""

    def __init__(self, name: str, task: str, lang: str = "ara+eng", psm: int = 7):
        if shutil.which("tesseract") is None:
            raise RuntimeError(
                "tesseract binary not installed on host (install `tesseract-ocr` and `tesseract-ocr-ara`)"
            )
        self.name = name
        self.task = task
        self._lang = lang
        self._psm = int(psm)

    def predict(self, sample_path: Path) -> str:
        import subprocess

        out = subprocess.check_output(
            ["tesseract", str(sample_path), "stdout", "-l", self._lang, "--psm", str(self._psm)],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return " ".join(out.split())
