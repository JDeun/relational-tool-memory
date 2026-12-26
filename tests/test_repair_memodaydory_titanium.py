import unittest

import rtm_repair_memodaydory_titanium as t
import torch


class Titanium(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t.setup()
        cls.stack = t.make(172014)
        cls.x = torch.arange(48, dtype=t.DT).view(2, 4, 3, 2) / 100

    def test_zero(self):
        y = t.read(self.stack, torch.zeros_like(self.x[:1]), 4)
        torch.testing.assert_close(y[0], t.baseline(self.stack), atol=t.TOL, rtol=0)
        self.assertFalse(torch.equal(y[:, 0], y[:, 1]))

    def test_isolation(self):
        before = tuple(p.state.clone() for p in self.stack.prev)
        y = t.read(self.stack, self.x, 2)
        self.assertEqual(y.shape, (2, 4, 8))
        torch.testing.assert_close(
            y[1:], t.read(self.stack, self.x[1:], 2), atol=t.TOL, rtol=0
        )
        for a, b in zip(before, self.stack.prev, strict=True):
            self.assertTrue(torch.equal(a, b.state))

    def test_gradient(self):
        for site in t.SITES:
            x = self.x[:1].clone().requires_grad_()
            grads = []
            for direct in (False, True):
                y = t.read(self.stack, x, site, direct)
                grads.append(torch.autograd.grad(y.square().sum(), x)[0])
            self.assertGreater(float(grads[0].abs().max()), 0)
            torch.testing.assert_close(*grads, atol=t.TOL, rtol=t.TOL)

    def test_modes(self):
        for site in t.SITES:
            torch.testing.assert_close(
                t.read(self.stack, self.x, site),
                t.read(self.stack, self.x, site, True),
                atol=t.TOL,
                rtol=0,
            )

    def test_shape(self):
        with self.assertRaises(ValueError):
            t.read(self.stack, self.x[:, :, :2], 2)
        with self.assertRaises(ValueError):
            t.read(self.stack, self.x, 3)
