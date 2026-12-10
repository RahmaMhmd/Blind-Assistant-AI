import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_LINES = 100
MAX_COMMENTS = 3


def code_files():
    for pattern in ("*.py", "*.json"):
        for file in ROOT.rglob(pattern):
            parts = file.relative_to(ROOT).parts
            if "build" not in parts and ".dart_tool" not in parts:
                yield file


class LimitsTest(unittest.TestCase):
    def test_file_size_and_comments(self):
        for file in code_files():
            lines = file.read_text(encoding="utf-8").splitlines()
            self.assertLessEqual(len(lines), MAX_LINES, str(file))
            if file.suffix == ".py":
                comments = [line for line in lines if line.lstrip().startswith("#")]
                self.assertLessEqual(len(comments), MAX_COMMENTS, str(file))


if __name__ == "__main__":
    unittest.main()
