"""R1835. Brute-force checks of constrained quadratic recovery."""

import unittest

import numpy as np
import rtm_trust_analog_learn_bound as study


class Selection(unittest.TestCase):
    def test_flat(self):
        x = np.ones(9)
        r = study.bound(0.3 * x, np.zeros((2, 9)), 0.1, x, x * 0.3, x * 1.2)
        for v in r.values():
            np.testing.assert_array_equal(v, np.zeros(9))

    def test_grid(self):
        rng = np.random.default_rng(183501)
        x = rng.normal(size=(2, 17)) * 0.1
        p, q = rng.random((2, 4, 17)) * 2
        m = rng.random(17)
        y = rng.integers(2, size=17)
        r = study.bound(m, x, 0.1, y, p, q)
        lo = np.minimum(1, np.minimum(p, q))
        hi = np.maximum(1, np.maximum(p, q))

        def loss(h):
            return 0.9 * (y - m - h * x[0]) ** 2 + 0.1 * (y - m - h * x[1]) ** 2

        brute = loss(1) - loss(np.linspace(lo, hi, 2001)).min(0)
        self.assertLess(np.abs(brute - r["joint"]).max(), 1e-7)
        self.assertTrue((brute <= r["joint"] + 1e-14).all())
