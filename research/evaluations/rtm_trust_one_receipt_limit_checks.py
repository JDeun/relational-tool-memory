"""Check exact stopping thresholds against direct enumeration on tied values."""

import unittest

import numpy as np
import rtm_trust_one_receipt_limit as lim


class ThresholdTest(unittest.TestCase):
    def test_all_thresholds(self):
        rng = np.random.default_rng(146701)
        for shape in ((10, 2, 2), (16, 64, 2), (1, 6, 2)):
            v = rng.integers(5, size=shape) / 8
            cost = rng.uniform(size=shape)
            curve = lim.sweep(v, cost)
            for q in [-1.0, 1.0, *np.unique(v), *np.nextafter(np.unique(v), np.inf)]:
                t, j = lim.plan.choose(v, q).T
                direct = cost[np.arange(len(v)), t, j].mean()
                self.assertAlmostEqual(lim.at(curve, q), direct)
            self.assertAlmostEqual(
                lim.best(curve)["brier"], min(lim.at(curve, curve[0]))
            )

    def test_single_slot(self):
        v = np.zeros((2, 1, 2))
        cost = np.ones_like(v)
        cost[:, :, 1] = 0
        curve = lim.sweep(v, cost)
        self.assertEqual(lim.at(curve, 0.0), 1.0)

    def test_paths(self):
        rng = np.random.default_rng(146702)
        y = rng.integers(2, size=(6, 8))
        p = rng.random(y.shape)
        sides = rng.random((6, 8, 2, 2))
        flags = rng.integers(2, size=(6, 2)).astype(bool)
        cost = lim.table(y, p, sides, flags)
        for t in range(8):
            for j in range(2):
                a = np.tile([t, j], (6, 1))
                paths = lim.plan.paths(p, sides, a)
                chosen = np.where(flags[:, j, None], paths[:, :, 1], paths[:, :, 0])
                np.testing.assert_allclose(
                    cost[:, t, j], ((chosen - y) ** 2).mean(1), atol=1e-15, rtol=0
                )
