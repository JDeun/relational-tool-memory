import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from research.runtime.rtm_two_stage_trust import TwoStageTrust


@unittest.skipIf(torch is None, "PyTorch is optional")
class TestTwoStageTrust(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor(
            [
                [1, 0, 0, 0, 1, 0.2, 0, 0],
                [1, 0, 1, 0, 1, 0.2, 0, 2],
                [1, 0, 1, 1, 1, 0.2, 0, 2],
            ],
            dtype=torch.float64,
        )
        self.a = self.x.new_tensor([[0.6, -0.5]]).repeat(3, 1)
        self.b = self.x.new_tensor([[0.2, -0.9]]).repeat(3, 1)
        self.gate = TwoStageTrust(
            self.x.new_full((3, 2), 0.05), self.x.new_full((24, 9), 0.5)
        )
        with torch.no_grad():
            self.gate.logits.fill_(-1000.0)
            self.gate.logits[:, :, 1] = 0
            self.gate.logits[20, 2, 1] = -1000
            self.gate.logits[20, 2, 3] = 0

    def test_phase_specific_fallback(self):
        p = self.gate.probabilities(self.x, self.a, self.b)
        expected = self.x.new_tensor(
            [[0.5, 0.5, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1], [0, 0, 0, 0.5, 0, 0.5]]
        )
        torch.testing.assert_close(p, expected, atol=0, rtol=0)
        self.gate.trust.zero_()
        y = self.gate.probabilities(self.x, self.a, self.b)
        self.assertEqual(y.argmax(-1).tolist(), [0, 5, 5])

    def test_no_future_read_and_exact_restoration(self):
        def predict(current):
            return self.gate(
                self.x,
                self.a,
                current,
                self.x.new_full((3,), 0.1),
                self.x.new_tensor([[0.8, 0.2, 0.3, 0.4, 0.5]]).repeat(3, 1),
            )

        y = predict(self.b)
        changed = predict(-self.b)
        self.assertTrue(torch.equal(y[:2], changed[:2]))
        self.assertFalse(torch.equal(y[2], changed[2]))
        self.assertTrue(torch.equal(y, predict(self.b)))
        with self.assertRaises(ValueError):
            predict(self.b[:1])

    def test_no_middle_gradient(self):
        with torch.no_grad():
            self.gate.logits.zero_()
        self.gate.probabilities(self.x, self.a, self.b)[:, 2].sum().backward()
        self.assertGreater(self.gate.logits.grad[0].abs().sum(), 0)
        self.assertEqual(self.gate.logits.grad[16].count_nonzero(), 0)
        self.assertGreater(self.gate.logits.grad[20].abs().sum(), 0)
