import unittest
from itertools import product

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from research.runtime.rtm_phase_trust import PhaseTrustGate


@unittest.skipIf(torch is None, "PyTorch is optional")
class TestPhaseTrust(unittest.TestCase):
    def setUp(self):
        self.gate = PhaseTrustGate()
        self.common = torch.tensor(
            [
                [1, h, int(t > 0), int(t == 2), 0, p, 0]
                for t, h, p in product(range(3), range(2), (0.0, -0.1))
            ],
            dtype=torch.float64,
        )
        self.initial = torch.tensor([[0.07, -0.3]], dtype=torch.float64).expand(12, -1)
        self.current = torch.tensor([[-0.14, 0.28]], dtype=torch.float64).expand(12, -1)
        with torch.no_grad():
            self.gate.logits.copy_(
                torch.arange(360, dtype=torch.float64).sin().reshape(12, 5, 6)
            )

    def test_time(self):
        x = self.current.clone().requires_grad_()
        old = self.gate.probabilities(self.common, self.initial, x)
        new = self.gate.probabilities(self.common, self.initial, -x)
        self.assertTrue(torch.equal(old[:8], new[:8]))
        self.assertFalse(torch.equal(old[8:], new[8:]))
        old[:, 0].sum().backward()
        self.assertEqual(x.grad[:8].abs().sum().item(), 0.0)
        self.assertGreater(x.grad[8:].abs().sum().item(), 0.0)
        torch.testing.assert_close(self.gate.state(self.common), torch.arange(12))

    def test_no_memory_and_restore(self):
        zero = torch.zeros_like(self.current)
        f = self.gate.probabilities
        on = f(self.common, self.initial, self.current)
        off = f(self.common, zero, zero)
        torch.testing.assert_close(off, self.gate.logits[:, 0].softmax(-1))
        self.assertFalse(torch.equal(on, off))
        self.assertTrue(torch.equal(on, f(self.common, self.initial, self.current)))
        self.assertTrue(
            torch.equal(off[8:], f(self.common, self.initial, self.initial)[8:])
        )

    def test_blend(self):
        p = self.common[:, 5] + 0.5
        x = torch.linspace(0.1, 0.9, 60, dtype=p.dtype).reshape(12, 5)
        pred = self.gate(self.common, self.initial, self.current, p, x)
        options = torch.cat((p[:, None], x), 1)
        self.assertTrue(((pred >= options.amin(1)) & (pred <= options.amax(1))).all())
        self.assertEqual(self.gate.logits.numel(), 360)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda a, b: self.gate(self.common, a, b, p, x),
                (
                    self.initial.clone().requires_grad_(),
                    self.current.clone().requires_grad_(),
                ),
            )
        )

    def test_bad_phase(self):
        flags = self.common.clone()
        flags[0, 3] = 1
        with self.assertRaises(ValueError):
            self.gate.probabilities(flags, self.initial, self.current)
        with self.assertRaises(ValueError):
            self.gate.encode(self.common, self.initial, self.current[:1])
