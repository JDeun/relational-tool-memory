import unittest

import rtm_repair_memodaydory_larch as l
import torch


class Larch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack = l.t.make(1743198)
        cls.write = torch.arange(-6, 6, dtype=l.DT).view(2, 6) / 8
        cls.tokens = torch.tensor([4, 7])

    def test_query_reference(self):
        old = l.ash.initial(self.stack, 2)
        for direct in (False, True):
            mode = "direct" if direct else "literal"
            a, x = l.ash.step(self.stack, old, 4, self.tokens, self.write, mode)
            b, y = l.step(self.stack, old, self.tokens, self.write, "q", direct)
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(x, y)

    def test_state_and_expiring_tap(self):
        old = l.ash.initial(self.stack, 2)
        baseline = old[-1].tail.clone()
        _, plain = l.step(self.stack, old, self.tokens, 0 * self.write, "v")
        for channel in ("q", "v"):
            h, a = l.step(self.stack, old, self.tokens, self.write, channel)
            y, b = l.step(self.stack, old, self.tokens, self.write, channel, True)
            torch.testing.assert_close(h, y, atol=l.TOL, rtol=0)
            torch.testing.assert_close(a, b, atol=l.TOL, rtol=0)
            torch.testing.assert_close(a[-1].tail, plain[-1].tail, atol=0, rtol=0)
            self.assertEqual(torch.equal(a[-1].state, plain[-1].state), channel == "q")
        torch.testing.assert_close(old[-1].tail, baseline)

    def test_final_output_gradient(self):
        w = torch.stack([self.write, 0 * self.write, 0 * self.write])
        p = torch.zeros(2, 3, 8, dtype=l.DT)
        p[:, -1] = 1
        for channel in ("q", "v"):
            a = l.differentiated(self.stack, w, channel, False, p)[2]
            b = l.differentiated(self.stack, w, channel, True, p)[2]
            torch.testing.assert_close(a, b, atol=1e-8, rtol=0)
            self.assertEqual(bool(a.abs().max() > 1e-12), channel == "v")

    def test_value_finite_difference(self):
        old = l.ash.initial(self.stack, 2)

        def scalar(w):
            return l.step(self.stack, old, self.tokens, w, "v")[0].sum()

        w = self.write.clone().requires_grad_()
        grad = torch.autograd.grad(scalar(w), w)[0]
        eps = 1e-6
        slope = (scalar(self.write + eps) - scalar(self.write - eps)) / (2 * eps)
        torch.testing.assert_close(grad.sum(), slope, atol=1e-8, rtol=1e-5)

    def test_bad_channels(self):
        with self.assertRaises(ValueError):
            l.step(self.stack, (), self.tokens, self.write, "k")
        with self.assertRaises(ValueError):
            l.step(self.stack, (), self.tokens, self.write[:, :5], "v")
