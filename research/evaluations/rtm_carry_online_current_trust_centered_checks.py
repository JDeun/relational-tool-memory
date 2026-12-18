"""R2442. Verify paired derivatives, weighted centering and pointwise inference."""

import unittest

import numpy as np
import rtm_carry_online_current_trust_centered as fit
import torch


class Paired(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2442)
        self.s = torch.from_numpy(rng.normal(size=(2, 9, 4)))
        self.group = torch.from_numpy(rng.integers(0, 2, (2, 9, 4))) + 2 * torch.arange(
            4
        )
        self.base = torch.linspace(0.1, 0.9, 8, dtype=torch.float64)

    def test_roll(self):
        pairs = fit.paired()
        for p in pairs.reshape(2, 128, 2):
            self.assertEqual(len(set(p[:, 0].tolist())), 128)
            torch.testing.assert_close(p[:, 0], p[:, 1].roll(1))

    def test_derivatives(self):
        z = self.s.requires_grad_()
        a = fit.adjust(z, self.group, self.base)
        w = fit.W[None, :, None].expand_as(z)
        out = torch.zeros_like(z)
        for k in self.group.unique():
            mask = self.group == k
            m = (w[mask] @ z[mask].tanh()) / w[mask].sum()
            out[mask] = self.base[k] + 0.05 * (z[mask].tanh() - m)
            self.assertAlmostEqual(
                float(w[mask] @ a[mask].detach()), float(w[mask].sum() * self.base[k])
            )
        torch.testing.assert_close(a, out)
        torch.testing.assert_close(
            torch.autograd.grad(a.square().sum(), z)[0],
            torch.autograd.grad(out.square().sum(), z)[0],
        )

    def test_empty_groups(self):
        g = (self.group // 2) * 2
        a = fit.adjust(torch.ones_like(self.s), g, self.base)
        torch.testing.assert_close(a, self.base[g])

    def test_deployment(self):
        c = fit.mean(self.s.tanh(), self.group)
        a = fit.adjust(self.s, self.group, self.base, c)
        b = self.s.clone()
        b[1] = 100.0
        torch.testing.assert_close(fit.adjust(b, self.group, self.base, c)[0], a[0])
        torch.testing.assert_close(
            fit.adjust(self.s[:1], self.group[:1], self.base, c), a[:1]
        )


if __name__ == "__main__":
    unittest.main()
