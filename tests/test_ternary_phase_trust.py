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

    def test_confidence_cutoffs_and_phase(self):
        from research.runtime.rtm_ternary_phase_trust import ConfidencePhaseTrust

        layer = ConfidencePhaseTrust(self.cuts)
        self.assertEqual(layer.logits.numel(), 1296)
        x = self.common.clone()
        x[:, 5] = x.new_tensor([-0.5, 0.4999, 0.5])
        state, q = layer.encode(x, self.first, self.last)
        self.assertEqual(state.tolist(), [13, 4, 22])
        old = self.gate.encode(x, self.first, self.last)
        self.assertTrue(torch.equal(q, old[1]))
        with torch.no_grad():
            layer.logits.copy_(self.gate.logits.repeat(2, 1, 1))
        self.assertTrue(
            torch.equal(
                layer.probabilities(x, self.first, self.last),
                self.gate.probabilities(x, self.first, self.last),
            )
        )
        with torch.no_grad():
            layer.logits[12:, :, 0] += 2
        before = layer.probabilities(x, self.first, self.last)
        self.assertTrue(
            torch.equal(before[:2], layer.probabilities(x, self.first, -self.last)[:2])
        )
        self.assertFalse(
            torch.equal(before, self.gate.probabilities(x, self.first, self.last))
        )
        self.assertTrue(
            torch.equal(before, layer.probabilities(x, self.first, self.last))
        )

    def test_elapsed_only_uses_current_clock(self):
        from research.runtime.rtm_ternary_phase_trust import ElapsedPhaseTrust

        layer = ElapsedPhaseTrust(self.cuts)
        self.assertEqual(layer.logits.numel(), 1296)
        with torch.no_grad():
            layer.logits.copy_(self.gate.logits.repeat(2, 1, 1))
            layer.logits[12:, :, 0] += 2

        def at(age):
            return torch.cat([self.common, self.common.new_full((3, 1), age)], -1)

        def forecast(age):
            return layer.probabilities(at(age), self.first, self.last)

        self.assertTrue(torch.equal(forecast(0), forecast(1)))
        self.assertFalse(torch.equal(forecast(1), forecast(2)))
        self.assertTrue(torch.equal(forecast(2), forecast(20)))
        self.assertTrue(
            torch.equal(
                forecast(0), self.gate.probabilities(self.common, self.first, self.last)
            )
        )
        self.assertTrue(
            torch.equal(
                forecast(2)[:2], layer.probabilities(at(2), self.first, -self.last)[:2]
            )
        )
        for bad in [-1, 0.5, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                forecast(bad)
        with self.assertRaises(ValueError):
            layer.state(self.common)
