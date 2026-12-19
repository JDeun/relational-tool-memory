import itertools
import unittest

import numpy as np
import rtm_carry_online_budget_order_bound as bound


class BoundTest(unittest.TestCase):
    def test_equations_and_extrema(self):
        rng = np.random.default_rng(5309)
        z = rng.random((3, 40))
        p = rng.random(40)
        y = rng.integers(0, 2, 40)
        k = rng.integers(0, 3, z.shape)
        w = rng.random(z.shape)
        w /= w.sum()
        row = bound.statistics(z, p, y, k, w)
        mu = z.mean(0)

        def direct(t):
            pred = mu + t[k] * (z - mu)
            return (w * ((y - p) ** 2 - (y - pred) ** 2)).sum()

        t = rng.random(24)
        g = bound.decode(row, t)
        np.testing.assert_allclose(
            g[:3],
            [direct(t), direct(np.ones(24)), direct(np.zeros(24))],
            atol=1e-14,
            rtol=0,
        )
        grid = max(
            direct(np.array(v))
            for v in itertools.product(np.linspace(0, 1, 11), repeat=3)
        )
        self.assertGreaterEqual(g[3] + 1e-14, grid)
        optimum = bound.optimum(row[2:26], row[26:])
        self.assertAlmostEqual(g[3], direct(optimum))
        err = np.minimum((y - mu) ** 2, (y - z) ** 2)
        self.assertAlmostEqual(g[4], (w * ((y - p) ** 2 - err)).sum())

    def test_segment_endpoints_and_missing_bins(self):
        z = np.array([[0, 1], [1, 0], [0.5, 0.5]])
        y = np.array([1, 0])
        key = np.zeros_like(z, dtype=int)
        w = np.ones_like(z) / 6
        row = bound.statistics(z, y, y, key, w)
        g = bound.decode(row, np.zeros(24))
        self.assertLess(g[3], g[4])
        self.assertEqual(g[2], g[3])
        with self.assertRaises(ValueError):
            bound.optimum(np.zeros(2), np.ones(2))
        with self.assertRaises(ValueError):
            bound.statistics(z, y, y * 0.8, key, w)

    def test_combine_then_optimize(self):
        z = np.array([[0.8], [0.2], [0.5]])
        w = np.array([[1.0], [0.0], [0.0]])
        key = np.zeros_like(w, dtype=int)
        a, b = [
            bound.statistics(z, np.array([0.5]), np.array([y]), key, w) for y in (0, 1)
        ]

        def best(stat):
            return bound.decode(stat, np.ones(24))[3]

        self.assertGreater(best(a) + best(b), best(a + b))
