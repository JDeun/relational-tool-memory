import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_frontier as f


class FrontierTest(unittest.TestCase):
    def test_brier(self):
        rng = np.random.default_rng(5504)
        y = rng.integers(0, 2, 500)
        p, q, r = rng.random((3, 500))

        def score(a):
            return ((y - p) ** 2 - (y - q - a * (r - q)) ** 2).mean()

        poly = f.polynomial(np.array([score(a) for a in (0, 0.5, 1)]))
        for x in rng.random(100):
            self.assertAlmostEqual(score(x), f.gain(poly, x), places=13)
        self.assertAlmostEqual(poly[2], ((r - q) ** 2).mean())

    def test_constraints(self):
        guards = np.array([[-0.2, 1, 0], [0.6, -1, 0]], float)
        curve = np.array([0.3, 1.6, 1])
        self.assertAlmostEqual(f.analyze(curve, guards)["safeRate"], 0.6, places=9)
        self.assertIsNone(
            f.analyze(curve, guards - [[0.55, 0, 0], [0, 0, 0]])["safeRate"]
        )
        self.assertIsNone(f.interval(np.array([-1.0, 0.0, 0.0])))
        self.assertEqual(f.interval(np.zeros(3)), [0.0, 1.0])
        self.assertEqual(f.peak(np.array([0.0, 1.0, 0.0])), 1.0)

    def test_tangent(self):
        p = np.array([-0.25 - f.EPS, 1.0, 1.0])
        p[0] = np.nextafter(p[0], 0)
        lower, upper = f.interval(p)
        self.assertLessEqual(lower, 0.5)
        self.assertGreaterEqual(upper, 0.5)
        self.assertLess(upper - lower, 1e-6)
        with self.assertRaises(ValueError):
            f.polynomial(np.array([0.0, -1.0, 0.0]))
