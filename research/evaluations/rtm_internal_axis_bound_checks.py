"""The rectangle certificate must cover every feasible point, even at budget limits."""

import unittest

import numpy as np
import rtm_internal_axis_bound as axis


class AxisChecks(unittest.TestCase):
    def test_grid(self):
        rng = np.random.default_rng(98001)
        x = rng.dirichlet(np.ones(6), 24).reshape(24, 3, 2)
        y = rng.integers(2, size=24)
        s = rng.normal(size=(24, 3))
        base = ((x[:, :, 1].sum(-1) - y) ** 2).mean()
        a, b = np.meshgrid(np.linspace(0, 1, 51), np.linspace(0, 1, 51))
        grid = np.stack([np.zeros_like(a), a, b], -1)
        pred = axis.direct.forecast(x[None, None], grid[:, :, None, :] * (s - s[:, :1]))
        dense = base - ((pred - y) ** 2).mean(-1).min()
        for budget in (4, 20, 500):
            r = axis.bound(x, s, y, budget)
            self.assertLessEqual(r["evaluated"], budget)
            self.assertLessEqual(dense, r["upper"])
            self.assertAlmostEqual(
                r["attained"], axis.bound(x, s + 3, y, budget)["attained"]
            )

    def test_zero(self):
        r = axis.bound(np.ones((4, 3, 2)) / 6, np.ones((4, 3)), np.ones(4))
        self.assertEqual(r["evaluated"], 4)
        self.assertEqual(r["result"], "below")
