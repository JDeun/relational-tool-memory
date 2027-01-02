"""Compare monotone optimization with enumeration and test the grid correction."""

import unittest
from itertools import product

import numpy as np
import rtm_carry_online_current_trust_monotone as dp


class Bounds(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(2518)
        ix = np.arange(4)
        for _ in range(8):
            rewards = rng.integers(-5, 5, size=(4, 3))
            for k in dp.KINDS:
                paths = np.array(list(product(range(3), repeat=4)))
                d = np.diff(paths, axis=1)
                ok = {
                    "fixed": d == 0,
                    "increasing": d >= 0,
                    "decreasing": d <= 0,
                    "unrestricted": d < 4,
                }[k]
                valid = paths[ok.all(1)]
                best = rewards[ix, valid].sum(1).max()
                found = dp.solve(rewards, k)
                self.assertTrue((valid == found).all(1).any())
                self.assertEqual(rewards[ix, found].sum(), best)

    def test_dual(self):
        a = np.array([[[1.0, -3.0]], [[-3.0, 1.0]], [[2.0, 2.0]], [[2.0, 2.0]]])
        r = dp.analyze(a, np.full(4, 0.1), "fixed")
        self.assertEqual(r["lower"], -3.0)
        self.assertAlmostEqual(r["upper"], -1.0)
        self.assertAlmostEqual(r["continuous"], -0.9)
        self.assertTrue(r["excluded"])

    def test_round(self):
        rng = np.random.default_rng(251801)
        b, f, a, w = rng.uniform(size=(4, 1000))
        y = rng.integers(2, size=len(b))
        s, t = rng.normal(size=(2, len(b)))
        w /= w.sum()

        def risk(u):
            return (b + (f - b) / (1 + np.exp(-s - u * t)) - y) ** 2

        diff = np.abs(risk(a) - risk(a.round(2)))
        self.assertLess(float(diff @ w), dp.bound(f - b, t, w))
        self.assertTrue((np.diff(np.sort(a).round(2)) >= 0).all())

    def test_objectives(self):
        w = dp.objectives()
        self.assertEqual(w.shape, (599, 4))
        self.assertTrue((w >= 0).all())
        np.testing.assert_allclose(w.sum(1), 1.0, rtol=0, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
