import csv
import tempfile
import unittest
from pathlib import Path

from src.training import kws_data as kd
from src.training import kws_metrics as km
from src.training import kws_smoke


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.sheet = kws_smoke.build(Path(cls.tmp.name))
        cls.rows = kd.read_sheet(cls.sheet)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_missing_column_rejected(self):
        bad = Path(self.tmp.name) / "bad.csv"
        bad.write_text("file,speaker\na.wav,s1\n")
        with self.assertRaises(ValueError):
            kd.read_sheet(bad)

    def test_duplicate_file_rejected(self):
        dup = Path(self.tmp.name) / "dup.csv"
        with open(dup, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(kd.COLUMNS)
            w.writerow(["a.wav", "s1", "train", "WAKE_WORD", "p", "t", "1", "quiet_room", "1"])
            w.writerow(["a.wav", "s1", "train", "WAKE_WORD", "p", "t", "1", "quiet_room", "1"])
        with self.assertRaises(ValueError):
            kd.read_sheet(dup)

    def test_labels_background_first_and_wake_present(self):
        labels = kd.labels_from_rows(self.rows)
        self.assertEqual(labels[0], kd.BACKGROUND)
        self.assertIn(kd.WAKE, labels)
        self.assertNotIn("UNKNOWN", labels)

    def test_unknown_intent_maps_to_background(self):
        labels = kd.labels_from_rows(self.rows)
        unk = next(r for r in self.rows if r.intent == "UNKNOWN")
        self.assertEqual(kd.label_of(unk, labels), kd.BACKGROUND)

    def test_test_split_is_locked(self):
        with self.assertRaises(kd.LockedTestError):
            kd.select(self.rows, "test")
        self.assertTrue(kd.select(self.rows, "test", allow_test=True))

    def test_loso_never_contains_test_speakers(self):
        test_speakers = {r.speaker for r in self.rows if r.split == "test"}
        folds = list(kd.loso_folds(self.rows))
        self.assertEqual(len(folds), 3)
        for held, tr, dev in folds:
            used = {r.speaker for r in tr + dev}
            self.assertFalse(used & test_speakers)
            self.assertNotIn(held, {r.speaker for r in tr})
            self.assertEqual({r.speaker for r in dev}, {held})

    def test_loso_needs_two_speakers(self):
        one = [r for r in self.rows if r.speaker == "s1"]
        with self.assertRaises(ValueError):
            list(kd.loso_folds(one))

    def test_read_wav_is_16k_float(self):
        x = kd.read_wav(Path(self.tmp.name) / self.rows[0].file)
        self.assertEqual(x.dtype.name, "float32")
        self.assertLessEqual(float(abs(x).max()), 1.0)

    def test_negative_splits_lock_test(self):
        neg_rows = [
            {"file": "a.wav", "group": "g1", "split": "train", "duration_s": "2.5"},
            {"file": "b.wav", "group": "g2", "split": "dev", "duration_s": "2.5"},
            {"file": "c.wav", "group": "g3", "split": "test", "duration_s": "2.5"},
        ]
        self.assertEqual(len(kd.select_negatives(neg_rows, "train")), 1)
        self.assertEqual(len(kd.select_negatives(neg_rows, "dev")), 1)
        with self.assertRaises(kd.LockedTestError):
            kd.select_negatives(neg_rows, "test")
        self.assertEqual(len(kd.select_negatives(neg_rows, "test", allow_test=True)), 1)


class MetricTests(unittest.TestCase):
    def recs(self):
        out = []
        for spk in ("a", "b", "c", "d", "e", "f"):
            for cond in ("quiet_room", "tv_kitchen"):
                out.append({"speaker": spk, "intent": "WAKE_WORD", "condition": cond,
                            "pred": "WAKE_WORD" if cond == "quiet_room" else None})
        out.append({"speaker": "a", "intent": "STOP_CANCEL", "condition": "quiet_room", "pred": "WAKE_WORD"})
        return out

    def test_frr_per_command_and_condition(self):
        t = km.frr_table(self.recs())
        self.assertEqual(t["WAKE_WORD|quiet_room"]["frr"], 0.0)
        self.assertEqual(t["WAKE_WORD|tv_kitchen"]["frr"], 1.0)
        self.assertEqual(t["WAKE_WORD|ALL"]["frr"], 0.5)
        self.assertEqual(t["STOP_CANCEL|quiet_room"]["wrong_keyword"], 1)

    def test_interval_needs_five_speakers(self):
        few = [r for r in self.recs() if r["speaker"] in ("a", "b")]
        self.assertIsNone(km.bootstrap_frr_by_speaker(few))
        ci = km.bootstrap_frr_by_speaker(self.recs())
        self.assertLessEqual(ci[0], ci[1])

    def test_per_speaker(self):
        self.assertEqual(km.per_speaker_frr(self.recs())["b"]["frr"], 0.5)

    def test_refractory_merges_detections(self):
        times = [1.0, 1.25, 1.5, 5.0]
        scores = [0.9, 0.95, 0.9, 0.9]
        self.assertEqual(km.count_detections(times, scores, 0.8, 1.5), 2)

    def test_false_accepts_per_hour(self):
        self.assertEqual(km.false_accepts_per_hour([1, 10], [0.9, 0.9], 0.5, 0.5), 4.0)
        with self.assertRaises(ValueError):
            km.false_accepts_per_hour([1], [0.9], 0.5, 0)

    def test_threshold_for_max_fa(self):
        times = [10.0 * i for i in range(1, 11)]
        scores = [0.1 * i for i in range(1, 11)]
        thr = km.threshold_for_max_fa(times, scores, hours=1.0, max_per_hour=2)
        self.assertLessEqual(km.false_accepts_per_hour(times, scores, thr, 1.0), 2)
        self.assertGreater(thr, 0.0)
