import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from research.runtime.rtm_ternary_phase_trust import TernaryPhaseTrust


@unittest.skipIf(torch is None, "PyTorch is optional")
class TestTernaryTrust(unittest.TestCase):
    def setUp(self):
        self.cuts = torch.tensor(
            [[0.25, 0.125], [0.5, 0.125], [0.25, 0.25]], dtype=torch.float64
        )
        self.gate = TernaryPhaseTrust(self.cuts)
        self.common = self.cuts.new_tensor(
            [
                [1, 0, 0, 0, 0, 0.15, 0],
                [1, 0, 1, 0, 0, -0.25, 0],
                [1, 1, 1, 1, 1, 0.2, -0.1],
            ]
        )
        self.first = self.cuts.new_tensor([[0.25, -0.2], [0.4, 0.15], [-0.25, 0.25]])
        self.last = self.cuts.new_tensor([[0.1, 0.2], [0.8, 0.1], [0.0, -0.25]])
        with torch.no_grad():
            self.gate.logits.copy_(
                torch.sin(torch.arange(648).reshape(12, 9, 6) * 0.71)
            )

    def test_weak_includes_equality(self):
        self.assertEqual(sum(p.numel() for p in self.gate.parameters()), 648)
        state, q = self.gate.encode(self.common, self.first, self.last)
        self.assertEqual(state.tolist(), [0, 5, 10])
        self.assertEqual(q.argmax(-1).tolist(), [3, 5, 3])
        zero = torch.zeros_like(self.first)
        _, neutral = self.gate.encode(self.common, zero, zero)
        self.assertEqual(neutral.argmax(-1).tolist(), [4, 4, 4])

    def test_frozen_calibration(self):
        saved = self.gate.thresholds.clone()
        self.cuts.zero_()
        self.assertTrue(torch.equal(saved, self.gate.thresholds))
        with self.assertRaises(ValueError):
            TernaryPhaseTrust(-saved)

    def test_clock_restore_and_grad(self):
        f = self.gate.probabilities
        a = f(self.common, self.first, self.last)
        b = f(self.common, self.first, -self.last)
        self.assertTrue(torch.equal(a[:2], b[:2]))
        self.assertFalse(torch.equal(a[2], b[2]))
        self.assertTrue(torch.equal(a, f(self.common, self.first, self.last)))
        a[:, 1].sum().backward()
        self.assertGreater(self.gate.logits.grad.abs().sum().item(), 0)
