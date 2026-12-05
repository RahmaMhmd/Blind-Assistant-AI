import unittest

import numpy as np

from src.training import kws_augment as aug
from src.training import kws_features as kf


class FeatureTests(unittest.TestCase):
    def test_shape_and_cmn(self):
        x = np.random.default_rng(0).standard_normal(kf.WINDOW_SAMPLES).astype(np.float32) * 0.1
        f = kf.log_mel(x)
        self.assertEqual(f.shape, (kf.N_FRAMES, kf.N_MELS))
        self.assertEqual(kf.N_FRAMES, 148)
        self.assertLess(float(np.abs(f.mean(axis=0)).max()), 1e-4)

    def test_wrong_length_rejected(self):
        with self.assertRaises(ValueError):
            kf.log_mel(np.zeros(100, dtype=np.float32))

    def test_fit_window_pad_and_crop(self):
        self.assertEqual(kf.fit_window(np.ones(1000)).size, kf.WINDOW_SAMPLES)
        long = np.zeros(48000, dtype=np.float32)
        long[30000:32000] = 1.0
        w = kf.fit_window(long)
        self.assertEqual(w.size, kf.WINDOW_SAMPLES)
        self.assertGreater(float(w.sum()), 1999.0)

    def test_filterbank_nonnegative_and_nonempty(self):
        fb = kf.mel_filterbank()
        self.assertTrue((fb >= 0).all())
        self.assertTrue((fb.sum(axis=1) > 0).all())


class AugmentTests(unittest.TestCase):
    def test_mix_at_snr(self):
        rng = np.random.default_rng(0)
        clean = (0.1 * np.sin(np.linspace(0, 400, 16000))).astype(np.float32)
        noise = rng.standard_normal(16000).astype(np.float32)
        mixed = aug.mix_at_snr(clean, noise, 10.0, np.random.default_rng(1))
        resid = mixed - clean
        snr = 20 * np.log10(np.sqrt(np.mean(clean ** 2)) / np.sqrt(np.mean(resid ** 2)))
        self.assertAlmostEqual(float(snr), 10.0, delta=0.5)
        self.assertLessEqual(float(np.abs(mixed).max()), 1.0)

    def test_short_noise_is_tiled(self):
        out = aug.mix_at_snr(np.ones(1000, np.float32) * 0.1, np.ones(10, np.float32), 5.0,
                             np.random.default_rng(0))
        self.assertEqual(out.size, 1000)

    def test_speed_changes_length(self):
        x = np.zeros(16000, np.float32)
        self.assertLess(aug.speed_perturb(x, 1.1).size, 16000)
        self.assertGreater(aug.speed_perturb(x, 0.9).size, 16000)

    def test_spec_augment_keeps_shape_and_masks(self):
        f = np.ones((kf.N_FRAMES, kf.N_MELS), np.float32)
        out = aug.spec_augment(f, np.random.default_rng(3))
        self.assertEqual(out.shape, f.shape)
        self.assertEqual(float(f.min()), 1.0)
