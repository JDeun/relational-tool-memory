"""Check temporal independence and mean losses for timing carryover."""

import unittest

import numpy as np
import rtm_trust_carry_score as test

t = test.study


class Carry(unittest.TestCase):
    def test_order(self):
        rng = np.random.default_rng(1268)
        x = rng.uniform(0.1, 0.9, (8, 10))
        o = rng.permutation(8)
        q = x.copy()
        q[o[4:]] = 1e-5
        q[o[3], 5:] = 0.01
        for rate in t.RATES.values():
            a = t.weights(x, o, rate)
            b = t.weights(q, o, rate)
            np.testing.assert_array_equal(a[o[:3]], b[o[:3]])
            np.testing.assert_array_equal(a[o[3], :5], b[o[3], :5])
            np.testing.assert_allclose(a[o[0]], x[o[0]])
        np.testing.assert_allclose(t.weights(x, o, 1), x)

    def test_odds(self):
        # A prefix likelihood is cumulative. Count the terminal odds only once.
        a = np.array([[0.8, 0.8], [0.5, 0.8], [0.5, 0.5]])
        expected = [[0.8, 0.8], [0.8, 16 / 17], [16 / 17, 16 / 17]]
        np.testing.assert_allclose(t.weights(a, np.arange(3), 0), expected)
        self.assertAlmostEqual(t.weights(a, np.arange(3), 0.25)[1, 0], 0.725)
        a = np.repeat(np.array([[1e-8], [1 - 1e-8]]), 100, axis=0)
        self.assertTrue(np.isfinite(t.weights(a, np.arange(len(a)), 0)).all())

    def test_squared_loss(self):
        rng = np.random.default_rng(1269)
        x = rng.uniform(size=(32, 16))
        y = rng.integers(0, 2, 16)
        stats = np.stack([x.mean(0), (x**2).mean(0)], -1)
        np.testing.assert_allclose(test.loss(stats, y), ((x - y) ** 2).mean(0))
        self.assertTrue((test.loss(stats, y) > (x.mean(0) - y) ** 2).all())
        stats[:, 1] = 0
        with self.assertRaises(AssertionError):
            test.loss(stats, y)
