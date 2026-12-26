import unittest

import numpy as np
import rtm_carry_online_budget_stream_bound as study


class TestBound(unittest.TestCase):
    def test_mixture(self):
        r = study.frontier(np.array([4.0, 1.0, 0.0]), np.array([-2.0, 1.0, 0.0]))
        self.assertAlmostEqual(r["bound"], 2.0)
        self.assertAlmostEqual(r["penalty"], 1.0)
        self.assertAlmostEqual(r["weight"], 1 / 3)

    def test_fixed(self):
        for g in ([0.0, 1.0], [-1.0, 0.0], [1.0, 1.0]):
            r = study.frontier(np.array([1.0, 2.0]), np.array(g))
            self.assertEqual(r["bound"], 2.0)
        r = study.frontier(np.array([4.0, 1.0]), np.array([-1.0, 0.0]))
        self.assertEqual(r["bound"], 1.0)
        with self.assertRaises(ValueError):
            study.frontier(np.array([1.0]), np.array([-1.0]))

    def test_weak_duality(self):
        rng = np.random.default_rng(881)
        for _ in range(50):
            v, g = rng.normal(size=(2, 8))
            g[0] = 0.0
            r = study.frontier(v, g)
            mixtures = rng.dirichlet(np.ones(8), 200)
            valid = mixtures @ g >= 0
            self.assertTrue((mixtures[valid] @ v <= r["bound"] + 1e-12).all())
            self.assertTrue((v + r["penalty"] * g <= r["achieved"] + 1e-12).all())
