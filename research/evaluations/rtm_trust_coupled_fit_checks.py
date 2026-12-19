"""R1461. Check support, symmetry, cross products and numerical gradients."""

import unittest

import rtm_trust_coupled_fit as net
import torch


class CoupledTest(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(146101)
        w = torch.rand((20, 4), generator=rng, dtype=torch.float64)
        self.w = w / w.sum(1, keepdim=True)
        self.p = torch.rand((20, 4), generator=rng, dtype=torch.float64)
        self.s = torch.randn((20, 2), generator=rng, dtype=torch.float64)

    def test_cross_product(self):
        w, s = self.w, self.s
        u = net.update(w, s)
        torch.testing.assert_close(
            u[:, 0] * u[:, 3] * w[:, 1] * w[:, 2], u[:, 1] * u[:, 2] * w[:, 0] * w[:, 3]
        )
        torch.testing.assert_close(w, net.update(w, s * 0))
        off = torch.zeros_like(w)
        off[:, 0] = 1
        torch.testing.assert_close(net.predict(off, self.p, s), self.p[:, 0])
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda v: net.predict(w, self.p, v), (s.requires_grad_(),)
            )
        )

    def test_symmetry(self):
        idx = [0, 2, 1, 3]
        for avg in (True, False):
            pred = net.predict(self.w, self.p, self.s, avg)
            other = net.predict(self.w[:, idx], self.p[:, idx], self.s.flip(1), avg)
            torch.testing.assert_close(pred, other)

    def test_average_matches_separate_conditional_odds(self):
        w, p = self.w, self.p
        parts = []
        for j in (1, 2):
            on = [j, 3]
            off = [0, 3 - j]
            a = (w[:, on] * p[:, on]).sum(1) / w[:, on].sum(1)
            b = (w[:, off] * p[:, off]).sum(1) / w[:, off].sum(1)
            q = torch.sigmoid(
                torch.logit(w[:, on].sum(1)) + 4 * torch.tanh(self.s[:, j - 1] / 4)
            )
            parts.append(b + q * (a - b))
        torch.testing.assert_close(net.predict(w, p, self.s, True), 0.5 * sum(parts))
