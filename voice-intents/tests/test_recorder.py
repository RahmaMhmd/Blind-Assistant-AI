import copy
import csv
import tempfile
import unittest
import wave
from pathlib import Path
import numpy as np
from voice_intents.audio import check_clip
from voice_intents.files import settings
from voice_intents.recorder import load_recording_rows, run_recording


def fake_tone(seconds=0.8, amp=2000, sr=16000):
    t = np.arange(int(seconds * sr))
    return (amp * np.sin(2 * np.pi * 440 * t / sr)).astype(np.int16)


class RecorderTest(unittest.TestCase):
    def test_load_recording_rows_mixed_and_seeded(self):
        cfg = settings()
        rows_a = load_recording_rows(cfg)
        rows_b = load_recording_rows(cfg)
        self.assertEqual(len(rows_a), 130)
        self.assertEqual([r["id"] for r in rows_a], [r["id"] for r in rows_b])
        self.assertTrue(any(r["id"].startswith("N") for r in rows_a[:40]))
        self.assertTrue(any(r["id"].startswith("R") for r in rows_a[:40]))

    def test_check_clip_warnings(self):
        rec = settings()["recording"]
        self.assertEqual(check_clip(fake_tone(0.8, 2000), 16000, rec), [])
        self.assertIn("short clip", check_clip(fake_tone(0.2, 2000), 16000, rec)[0])
        self.assertIn("almost silent", check_clip(fake_tone(0.8, 10), 16000, rec))
        self.assertIn("clipped", check_clip(fake_tone(0.8, 32767), 16000, rec))

    def test_record_skip_redo_quit_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = copy.deepcopy(settings())
            cfg["paths"]["recordings_dir"] = tmp
            rows = load_recording_rows(cfg)
            actions = iter(["", "s", "r", "", "q"])
            stats = run_recording(
                "S01", "quiet", "laptop_mic", cfg=cfg,
                input_fn=lambda _: next(actions), print_fn=lambda *_: None,
                capture_fn=lambda sr, ch, dt, inp: fake_tone(0.6, 2000, sr),
            )
            self.assertEqual(stats, {"recorded": 2, "skipped": 1, "warnings": 0})
            sdir = Path(tmp) / "S01_quiet"
            wav0 = sdir / f"S01_quiet_{rows[0]['id']}.wav"
            wav1 = sdir / f"S01_quiet_{rows[1]['id']}.wav"
            self.assertTrue(wav0.exists() and wav1.exists())
            with wave.open(str(wav0), "rb") as w:
                self.assertEqual((w.getnchannels(), w.getsampwidth(), w.getframerate()), (1, 2, 16000))
            with (sdir / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
                mrows = list(csv.DictReader(f))
            self.assertEqual(len(mrows), 2)
            self.assertEqual(list(mrows[0].keys()), cfg["manifest_columns"] + ["kind"])
            self.assertEqual(mrows[0]["kind"], rows[0]["kind"])
            actions2 = iter(["", "q"])
            stats2 = run_recording(
                "S01", "quiet", "laptop_mic", cfg=cfg,
                input_fn=lambda _: next(actions2), print_fn=lambda *_: None,
                capture_fn=lambda sr, ch, dt, inp: fake_tone(0.6, 2000, sr),
            )
            self.assertEqual(stats2["recorded"], 1)
            self.assertTrue((sdir / f"S01_quiet_{rows[2]['id']}.wav").exists())

    def test_warning_offers_redo(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = copy.deepcopy(settings())
            cfg["paths"]["recordings_dir"] = tmp
            clips = iter([fake_tone(0.1, 10), fake_tone(0.6, 2000)])
            actions = iter(["", "r", "", "q"])
            stats = run_recording(
                "S01", "quiet", "laptop_mic", cfg=cfg,
                input_fn=lambda _: next(actions), print_fn=lambda *_: None,
                capture_fn=lambda sr, ch, dt, inp: next(clips),
            )
            self.assertEqual(stats, {"recorded": 1, "skipped": 0, "warnings": 2})


if __name__ == "__main__":
    unittest.main()
