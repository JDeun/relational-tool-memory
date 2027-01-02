"""Utility training and discretization invariants."""

import unittest

import rtm_trust_utility_fit as fit
import torch


class UtilityTest(unittest.TestCase):
    def test_rounding(self):
        x = (torch.arange(20, dtype=torch.float64) + 0.5) / 200
        for sign in (-1, 1):
            torch.testing.assert_close(fit.action(sign * x), sign * torch.arange(20))
            torch.testing.assert_close(
                fit.action(sign * (x + 1e-9)), sign * torch.arange(1, 21)
            )
        grid = torch.arange(-20, 21)
        torch.testing.assert_close(fit.action(grid.double() / 200), grid)
        self.assertEqual(fit.action(fit.center(torch.tensor(0.0))).item(), 0)

    def test_gradient(self):
        x = torch.tensor([-0.05, 0.0, 0.03], dtype=torch.float64, requires_grad=True)
        grid = torch.arange(-20, 21, dtype=torch.float64) / 200
        gain = torch.stack((grid, -grid, grid**2))
        self.assertTrue(torch.autograd.gradcheck(fit.objective, (x, gain)))
        g = torch.autograd.grad(fit.objective(x, gain), x)[0]
        self.assertLess(g[0], 0)
        self.assertGreater(g[1], 0)
        self.assertLess(g[2], 0)

    def test_fit(self):
        doc = {
            "order": torch.arange(128).repeat(16).reshape(64, 32).tolist(),
            "both": (torch.arange(-20, 21) / 200).repeat(128, 1).tolist(),
        }

        def signal(w, ids):
            return (w[0, 0].sigmoid() - 0.5).expand(len(ids))

        w, losses = fit.fit(doc, signal, "cpu")
        self.assertEqual(len(losses), 64)
        self.assertGreater(w[0, 0], 0)
        self.assertLess(losses[-1], losses[0])
        doc["order"][0][0] = 128
        with self.assertRaises(AssertionError):
            fit.fit(doc, signal, "cpu")
