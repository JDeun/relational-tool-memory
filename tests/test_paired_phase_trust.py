import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from research.runtime.rtm_paired_phase_trust import PairedPhaseTrust


@unittest.skipIf(torch is None, "PyTorch is optional")
class TestPairedTrust(unittest.TestCase):
    def setUp(self):
        self.gate = PairedPhaseTrust()
        self.common = torch.tensor(
            [[1, 0, 0, 0, 1, 0.2, 0], [1, 1, 1, 1, 0, -0.3, 0.05]], dtype=torch.float64
        )
        self.first = (self.common[:, 5:7], self.common[:, 4:6])
        self.second = tuple(-x for x in self.first)
        self.retained = torch.tensor([0.33, 0.75], dtype=torch.float64)
        self.choices = torch.arange(10, dtype=torch.float64).reshape(2, 5) / 10
        with torch.no_grad():
            for i, p in enumerate(self.gate.parameters()):
                p.copy_(
                    (torch.arange(p.numel(), dtype=p.dtype) * 0.17 + i)
                    .cos()
                    .reshape_as(p)
                )

    def test_forward(self):
        args = (self.retained, self.choices)
        a = self.gate.direct(self.common, *self.first, *args)
        b = self.gate.second(self.common, *self.second, *args)
        v = self.gate(self.common, self.first, self.second, *args)
        torch.testing.assert_close(v, (a + b) / 2)
        self.assertEqual(sum(p.numel() for p in self.gate.parameters()), 720)
        g = torch.autograd.grad(v.square().sum(), tuple(self.gate.parameters()))
        self.assertTrue(all(x.abs().sum() > 0 for x in g))

    def test_no_future(self):
        f = self.gate.probabilities
        ref = f(self.common, self.first, self.second)
        x = (self.second[0], self.second[1] + 0.1)
        changed = f(self.common, self.first, x)
        self.assertTrue(torch.equal(changed[0], ref[0]))
        self.assertFalse(torch.equal(changed[1], ref[1]))

    def test_remove_and_restore(self):
        f = self.gate.probabilities
        ref = f(self.common, self.first, self.second)
        zero = tuple(torch.zeros_like(x) for x in self.second)
        removed = f(self.common, self.first, zero)
        direct = self.gate.direct.probabilities(self.common, *self.first)
        neutral = self.gate.second.logits.softmax(-1)[
            self.gate.second.state(self.common), 0
        ]
        torch.testing.assert_close(removed, (direct + neutral) * 0.5)
        self.assertFalse(torch.equal(removed, ref))
        self.assertTrue(torch.equal(ref, f(self.common, self.first, self.second)))

    def test_symmetric(self):
        self.gate.second.load_state_dict(self.gate.direct.state_dict())
        torch.testing.assert_close(
            self.gate.probabilities(self.common, self.first, self.first),
            self.gate.direct.probabilities(self.common, *self.first),
        )
