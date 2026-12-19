import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from research.runtime.rtm_revision_gate import RevisionGate


@unittest.skipIf(torch is None, "PyTorch is optional")
class TestRevisionGate(unittest.TestCase):
    def setUp(self):
        self.gate = RevisionGate()
        self.common = torch.tensor(
            [[1, 1, 0, 0, 1, 0.25, 0], [1, 1, 1, 1, 0, 0.1, -0.075]],
            dtype=torch.float64,
        )
        self.start = self.common[:, 4:6]
        self.end = self.common[:, 5:]
        self.p = torch.tensor([0.4, 0.6], dtype=torch.float64)
        self.acts = torch.arange(12, dtype=torch.float64).reshape(2, 6) / 11

    def test_no_future_read(self):
        with torch.no_grad():
            self.gate.weight[9, 0] = 1
        x = self.end.clone().requires_grad_()
        pred = self.gate(self.common, self.start, x, self.p, self.acts)
        pred.sum().backward()
        self.assertEqual(float(x.grad[0].abs().sum()), 0.0)
        self.assertGreater(float(x.grad[1].abs().sum()), 0.0)
        changed = self.gate(self.common, self.start, -x, self.p, self.acts)
        self.assertTrue(torch.equal(changed[:1], pred[:1]))
        self.assertFalse(torch.equal(changed[1:], pred[1:]))

    def test_convex_and_reversible(self):
        args = (self.common, self.start, self.end, self.p, self.acts)
        expected = torch.cat([self.p[:, None], self.acts], 1)
        self.assertEqual(sum(p.numel() for p in self.gate.parameters()), 66)
        torch.testing.assert_close(self.gate(*args), expected.mean(1))
        with torch.no_grad():
            self.gate.weight.copy_(torch.linspace(-1.0, 1.0, 66).reshape(11, 6))
        before = self.gate(*args)
        self.assertTrue(torch.all(before >= expected.min(1).values))
        self.assertTrue(torch.all(before <= expected.max(1).values))
        zero = torch.zeros_like(self.start)
        removed = self.gate(self.common, zero, zero, self.p, self.acts)
        self.assertFalse(torch.equal(before, removed))
        self.assertTrue(torch.equal(before, self.gate(*args)))

    def test_weight_gradient(self):
        x = self.gate.features(self.common, self.start, self.end)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda w: self.gate.probabilities(x, w), (self.gate.weight,)
            )
        )

    def test_wrong_shape(self):
        with self.assertRaises(ValueError):
            self.gate.features(self.common[:, :6], self.start, self.end)
