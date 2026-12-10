import unittest

from voice_intents.files import read_json, settings
from voice_intents.normalizer import Normalizer


class NormalizerTest(unittest.TestCase):
    def test_cases(self):
        normalizer = Normalizer.from_settings()
        for case in read_json(settings()["paths"]["normalizer_cases"]):
            result = normalizer(case["raw"])
            self.assertEqual(result.text, case["text"], case["raw"])
            self.assertEqual(result.has_latin, case["has_latin"], case["raw"])


if __name__ == "__main__":
    unittest.main()
