import unittest
from voice_intents.files import read_json, settings
from voice_intents.normalizer import Normalizer
from voice_intents.phone_eval import text_diffs, timing_stats
from voice_intents.phone_report import render_phone_report


class PhoneEvalTest(unittest.TestCase):
    def test_timing_stats_short_vs_all(self):
        rows = [
            {"audio_seconds": "1.2", "decode_ms": "1100", "total_ms": "1150", "rtf": "0.95"},
            {"audio_seconds": "1.8", "decode_ms": "1700", "total_ms": "1760", "rtf": "0.98"},
            {"audio_seconds": "3.5", "decode_ms": "3200", "total_ms": "3300", "rtf": "0.94"},
        ]
        short = timing_stats(rows, 2.0)
        full = timing_stats(rows)
        self.assertEqual(short["n"], 2)
        self.assertEqual(full["n"], 3)
        self.assertLess(short["tot_med"], full["tot_med"])

    def test_text_diffs_and_warn_banner(self):
        cfg = settings()
        pcfg = read_json(cfg["paths"]["phone_validation"])
        vcfg = read_json(cfg["paths"]["validation"])
        norm = Normalizer.from_settings()
        phone = [
            {"id": "R001", "expected_text": "وقف", "asr_text": "وقف"},
            {"id": "R002", "expected_text": "كمل", "asr_text": "كمل يلا"},
        ]
        raw_d, norm_d, top = text_diffs(phone, {"R001": "وقف", "R002": "كمل"}, norm, 10)
        self.assertEqual((raw_d, norm_d, len(top)), (1, 1, 1))
        runs = {
            "t4": {
                "rows": [{"source": "clean", "kind": "canonical", "rss_mb": "650",
                          "wrong_executed": 0, "accepted_correct": 1, "false_accept": 0,
                          "ask_confirm_correct": 0, "ask_confirm_non_cmd": 0}],
                "meta": {"load_ms": 900, "peak_rss_mb": 650},
                "short_stats": {"n": 1, "dec_med": 2100.0, "dec_p95": 2100.0,
                                "tot_med": 2200.0, "tot_p95": 2200.0, "rtf_med": 1.4, "rtf_p95": 1.4},
                "all_stats": {"n": 1, "dec_med": 2100.0, "dec_p95": 2100.0,
                              "tot_med": 2200.0, "tot_p95": 2200.0, "rtf_med": 1.4, "rtf_p95": 1.4},
                "diffs": (0, 0, []),
            }
        }
        md = render_phone_report({}, runs, [], pcfg, vcfg)
        self.assertIn("ALERT:", md.splitlines()[2])


if __name__ == "__main__":
    unittest.main()
