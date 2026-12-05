import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

HAS_ORT = importlib.util.find_spec("onnxruntime") is not None

from src.training import kws_data as kd
from src.training import kws_eval, kws_smoke
from src.training.kws_features import N_FRAMES, N_MELS
from tests.kws.onnx_stub import build_linear_model


class EvalPipelineTests(unittest.TestCase):
    """Runs the evaluation script on synthetic smoke data with an untrained stub model."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.data = base / "dev_smoke"
        cls.sheet = kws_smoke.build(cls.data)
        labels = kd.labels_from_rows(kd.read_sheet(cls.sheet))
        cls.labels_path = base / "labels.json"
        cls.labels_path.write_text(json.dumps(labels))
        w = np.random.default_rng(0).standard_normal((N_MELS, len(labels))).astype("f4")
        cls.model = base / "stub.onnx"
        cls.model.write_bytes(build_linear_model(w, N_FRAMES, N_MELS))
        cls.out = base / "out"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_eval(self, split, *extra):
        kws_eval.main(["--sheet", str(self.sheet), "--audio-root", str(self.data),
                       "--model", str(self.model), "--labels", str(self.labels_path),
                       "--name", "stub", "--split", split, "--out", str(self.out), *extra])

    def test_test_split_refused_without_final(self):
        with self.assertRaises(kd.LockedTestError):
            self.run_eval("test")

    @unittest.skipUnless(HAS_ORT, "onnxruntime is not installed")
    def test_predictions_follow_contract(self):
        self.run_eval("train")
        path = self.out / "predictions" / "stub_train.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        self.assertEqual(len(rows), 48)
        for r in rows:
            self.assertEqual(set(r), {"id", "pred", "confidence", "latency_ms", "condition"})
            self.assertTrue(r["pred"] is None or r["pred"] in {"WAKE_WORD", "READ_DOCUMENT", "STOP_CANCEL"})
            self.assertGreater(r["latency_ms"], 0)

    @unittest.skipUnless(HAS_ORT, "onnxruntime is not installed")
    def test_smoke_withholds_metrics(self):
        self.run_eval("train", "--negatives", str(self.data / "negatives" / "neg_dev.wav"))
        folder = next((self.out / "reports").glob("*_stub_train"))
        result = json.loads((folder / "result.json").read_text())
        self.assertTrue(result["smoke"])
        self.assertTrue(set(result) <= {"card", "smoke", "metrics"})
        self.assertFalse((folder / "errors.csv").exists())
        neg = self.out / "predictions" / "stub_train_negatives.jsonl"
        self.assertGreater(len(neg.read_text().splitlines()), 100)

    @unittest.skipUnless(HAS_ORT, "onnxruntime is not installed")
    def test_final_allows_test_split(self):
        self.run_eval("test", "--final")
        self.assertTrue((self.out / "predictions" / "stub_test.jsonl").exists())

    @unittest.skipUnless(HAS_ORT, "onnxruntime is not installed")
    def test_score_stream_uses_winning_keyword_not_hardcoded_index(self):
        class MultiKwPred:
            labels = ["_BACKGROUND_", "WAKE_WORD", "STOP_CANCEL"]
            def probs(self, window):
                return np.array([0.05, 0.10, 0.85]), 1.0
        _, scores, keywords, _ = kws_eval.score_stream([self.data / "negatives" / "neg_dev.wav"], MultiKwPred())
        self.assertTrue(all(kw == "STOP_CANCEL" for kw in keywords))
        self.assertTrue(all(abs(sc - 0.85) < 1e-6 for sc in scores))

    def test_metrics_reported_when_not_smoke(self):
        rows = kd.select(kd.read_sheet(self.sheet), "test", allow_test=True)
        labels = json.loads(self.labels_path.read_text())
        preds = [{"pred": kd.label_of(r, labels) if kd.label_of(r, labels) != kd.BACKGROUND else None}
                 for r in rows]
        args = type("A", (), {"split": "test", "base_commit": "x", "threshold": 0.5})()
        res = kws_eval.build_result(rows, preds, labels, args, smoke=False, sheet_hash="h")
        self.assertEqual(res["n_speakers"], 2)
        self.assertIsNone(res["frr_interval_95_by_speaker"])
        self.assertIn("descriptive only, n=2 speakers", res["note"])


if __name__ == "__main__":
    unittest.main()
