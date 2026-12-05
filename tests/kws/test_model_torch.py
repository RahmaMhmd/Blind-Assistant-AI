import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class ModelTests(unittest.TestCase):
    def test_forward_shape_and_size(self):
        import torch
        from src.training.kws_model import INPUT_SHAPE, build_dscnn
        m = build_dscnn(5).eval()
        self.assertEqual(tuple(m(torch.zeros(*INPUT_SHAPE)).shape), (1, 5))
        self.assertLess(sum(p.numel() for p in m.parameters()), 100_000)
