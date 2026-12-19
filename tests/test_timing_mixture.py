import unittest

import numpy as np
from rtm_carry_online_budget_timing_mixture import certify, maximize, value


class TestMixture(unittest.TestCase):
    def test_linear(self):
        g = np.array(
            [[0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, -1.0]]
        )
        ans = certify(g, np.zeros((3, 2)))
        np.testing.assert_allclose(ans["rates"], [1 / 3, 1 / 3])
        self.assertAlmostEqual(ans["lower"], 1 / 3)
        self.assertAlmostEqual(ans["upper"], 1 / 3)

    def test_interior(self):
        g = np.array([[0.0, 0.2, -0.2, 0.0]])
        m = np.ones((1, 2))
        ans = certify(g, m)
        np.testing.assert_allclose(ans["rates"], [0.6, 0.4], atol=1e-6)
        self.assertAlmostEqual(ans["lower"], 0.52)
        with self.assertRaises(ValueError):
            certify(g, -m)

    def test_random(self):
        rng = np.random.default_rng(5346)
        for n in (2, 11, 32):
            u, e, l = rng.normal(size=(3, n)) * 1e-4
            g = np.stack([u, e, l, e + l - u], 1)
            m = rng.random((n, 2)) * 1e-3
            cert = certify(g, m)
            w = np.array(cert["weights"])
            z = maximize(w @ g, w @ m)
            best = min(value(g, m, np.array(cert["rates"])))
            self.assertLess(abs(best - w @ value(g, m, z)), 1e-12)
            self.assertTrue((w >= 0).all())
            self.assertAlmostEqual(w.sum(), 1.0)
