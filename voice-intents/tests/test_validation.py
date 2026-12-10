import unittest
from pathlib import Path
from voice_intents.asr_runner import check_manifest_audio
from voice_intents.engine import Engine
from voice_intents.files import ROOT, read_json, settings
from voice_intents.val_metrics import check_reopen_limits, eval_clip
from voice_intents.val_tune import split_lines_by_intent, tune_thresholds


class ValidationTest(unittest.TestCase):
    def test_manifest_audio_check_passes(self):
        cfg = settings()
        vcfg = read_json(cfg["paths"]["validation"])
        if not (ROOT / vcfg["paths"]["manifest"]).is_file():
            self.skipTest("recordings manifest missing")
        rows, errors = check_manifest_audio(vcfg["paths"]["manifest"], vcfg["checks"])
        self.assertEqual(len(rows), 130)
        self.assertEqual(errors, [])

    def test_reopen_limits_detect_crossings(self):
        cfg = settings()
        vcfg = read_json(cfg["paths"]["validation"])
        rows = [
            {"source": "clean", "kind": "canonical", "wrong_executed": 1, "accepted_correct": 0, "false_accept": 0},
            {"source": "clean", "kind": "near_command", "wrong_executed": 0, "accepted_correct": 0, "false_accept": 1},
        ]
        checks = {item["name"]: item["crossed"] for item in check_reopen_limits(rows, vcfg)}
        self.assertTrue(checks["wrong_executed_quiet"])
        self.assertTrue(checks["false_accept_normal_near_quiet"])
        self.assertTrue(checks["correct_accept_quiet"])

    def test_split_and_tune_excludes_near_command_and_broadcast(self):
        cfg = settings()
        vcfg = read_json(cfg["paths"]["validation"])
        if not (ROOT / vcfg["paths"]["manifest"]).is_file():
            self.skipTest("recordings manifest missing")
        model = read_json(cfg["paths"]["model"])
        rows, _ = check_manifest_audio(vcfg["paths"]["manifest"], vcfg["checks"])
        engine = Engine(model)
        eval_rows = [
            {**r, "source": "clean", "snr": "clean", "asr_text": r["expected_text"],
             "decode_ms": 1.0, "rtf": 0.1, **eval_clip(engine, r, r["expected_text"])}
            for r in rows
        ]
        excluded = set(vcfg["kinds"]["tune_excluded"])
        tune_ids, eval_ids = split_lines_by_intent(eval_rows, excluded, 0.5, 7)
        self.assertFalse(tune_ids & eval_ids)
        nc_ids = {r["id"] for r in eval_rows if r["kind"] in excluded}
        self.assertFalse(tune_ids & nc_ids)
        self.assertFalse(eval_ids & nc_ids)
        res = tune_thresholds(model, eval_rows, vcfg)
        self.assertIn("global_min_score", res["proposed"])
        self.assertGreater(res["base_eval_cmd"]["n"], 0)

    def test_ask_confirm_not_accepted_and_not_false_accept(self):
        class FakeEngine:
            def decide(self, raw):
                from voice_intents.engine import Decision
                return Decision("ask_confirm", "low_score", "pause", 0.30, 0.10, "resume", {}, raw)

        cmd_ev = eval_clip(FakeEngine(), {"expected_intent": "pause"}, "وقف")
        self.assertEqual((cmd_ev["accepted_correct"], cmd_ev["asked_confirm"], cmd_ev["ask_confirm_correct"], cmd_ev["wrong_executed"]), (0, 1, 1, 0))
        nc_ev = eval_clip(FakeEngine(), {"expected_intent": "out_of_scope"}, "وقف الباب")
        self.assertEqual((nc_ev["false_accept"], nc_ev["asked_confirm"], nc_ev["ask_confirm_non_cmd"]), (0, 1, 1))


if __name__ == "__main__":
    unittest.main()
