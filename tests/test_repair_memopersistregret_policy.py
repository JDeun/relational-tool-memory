import unittest

import numpy as np
import rtm_repair_memopersistregret_policy as p


class Balance(unittest.TestCase):
    def test_duality(self):
        for n in (1, 3, 12, 169 * 45):
            g = np.random.default_rng(n).normal(size=(n, 2))
            a, rho = p.balance(g)
            w = np.array([1 - rho, rho])
            regret = (np.maximum(g, 0) - a[:, None] * g).sum(0)
            lower = (np.maximum(g, 0) @ w - np.maximum(g @ w, 0)).sum()
            self.assertAlmostEqual(regret.max(), lower, places=9)
            self.assertLessEqual(((a > 0) & (a < 1)).sum(), 1)

    def test_special(self):
        x, r = p.balance(np.array([[1.0, -3.0]]))
        self.assertAlmostEqual(x[0], 0.25)
        self.assertAlmostEqual(r, 0.25)
        x, r = p.balance(np.array([[1.0, 1.0], [-1.0, -1.0], [0, 0]]))
        np.testing.assert_array_equal(x, [1, 0, 0])
        with self.assertRaises(ValueError):
            p.balance(np.ones((3, 3)))
