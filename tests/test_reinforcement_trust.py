import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from research.runtime.rtm_reinforcement_trust import ReinforcementTrust


@unittest.skipIf(torch is None, "PyTorch is optional")
class TestReinforcementTrust(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor(
            [
                [1, 0, 0, 0, 0, 0.2, 0, 0],
                [1, 1, 1, 0, 1, 0.2, 0, 1],
                [1, 0, 1, 1, 0, 0.2, 0, 2],
            ],
            dtype=torch.float64,
        )
        self.a = self.x.new_tensor([[0.4, -0.4]]).repeat(3, 1)
        self.b = self.x.new_tensor([[0.8, 0.4]]).repeat(3, 1)
        self.gate = ReinforcementTrust(
            self.x.new_full((3, 2), 0.05), self.x.new_ones(24, 9)
        )
        with torch.no_grad():
            self.gate.logits[20, 6, 2] = 8

    def test_no_early_update_or_gradient(self):
        y = self.gate.probabilities(self.x, self.a, self.b)
        self.assertTrue(torch.equal(y[:2], self.gate.fallback.expand(2, 6)))
        other = self.gate.probabilities(self.x, -self.a, self.a)
        self.assertTrue(torch.equal(y[:2], other[:2]))
        y[:, 2].sum().backward()
        grad = self.gate.logits.grad
        self.assertEqual(grad[:20].count_nonzero(), 0)
        self.assertGreater(grad[20, 6].abs().sum(), 0)

    def test_coordinate_sign_and_direction(self):
        signal = self.gate.signal(self.x, self.a, self.b)
        torch.testing.assert_close(signal[2], self.x.new_tensor([0.16, -0.32]))
        y = self.gate.probabilities(self.x, self.a, self.b)
        for sign in ([1, -1], [-1, 1], [-1, -1]):
            s = self.a.new_tensor(sign)
            self.assertTrue(
                torch.equal(y, self.gate.probabilities(self.x, self.a * s, self.b * s))
            )
        self.assertFalse(
            torch.equal(y, self.gate.probabilities(self.x, self.b, self.a))
        )
        for u, v in [(self.a, self.a), (self.a * 0, self.b)]:
            self.assertEqual(self.gate.signal(self.x, u, v).count_nonzero(), 0)

    def test_evidence_replacement_and_restore(self):
        def predict(current):
            return self.gate(
                self.x,
                self.a,
                current,
                self.x.new_full((3,), 0.1),
                self.x.new_tensor([[0.2, 0.9, 0.3, 0.4, 0.5]]).repeat(3, 1),
            )

        y = predict(self.b)
        self.assertGreater(y[2], 0.85)
        self.assertLess(predict(-self.b)[2], 0.65)
        self.assertTrue(torch.equal(y, predict(self.b)))
        with self.assertRaises(ValueError):
            predict(self.b[:1])
