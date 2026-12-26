import unittest

import numpy as np
import rtm_carry_online_budget_change_factor as a


class FactorTest(unittest.TestCase):
    def test_support_before_refresh(self):
        r = np.random.default_rng(5315)
        v = r.random((2, 24, 3))
        v[:, :16, ::2] = 0
        static = v.sum(-1)
        rates = a.crossed_rates([static, v.reshape(2, 72)])
        np.testing.assert_allclose(
            rates[:2, 1:48:3], rates[2:4, 1:48:3], rtol=0, atol=1e-14
        )
        self.assertGreater(abs(rates[0, 1:48:3] - rates[3, 1:48:3]).max(), 0)
        with self.assertRaises(AssertionError):
            a.crossed_rates([static + 1, v.reshape(2, 72)])

    def test_gain(self):
        r = np.random.default_rng(17)
        idx = r.integers(0, 72, 90)
        y = r.integers(0, 2, 90)
        p, ref = r.random((2, 90))
        delta = r.random((3, 90)) - ref
        weights = r.random((3, 90))
        row = a.stats(idx, y, p, ref, delta, weights)
        rates = r.random((6, 72))
        direct = [
            (weights * ((y - p) ** 2 - (y - ref - t[idx] * delta) ** 2)).sum()
            for t in rates
        ]
        np.testing.assert_allclose(a.gain(row, rates), direct, atol=1e-13, rtol=0)

    def test_no_effect(self):
        g = np.array([0.0, 2.0, 0.0, 2.0, 1.0, 0.0])
        np.testing.assert_array_equal(a.effects(g), [0, 0, 2, 2, 0, 2, 2])
        x = np.zeros((3, 2, 6))
        x[..., 2:4] = 1
        np.testing.assert_array_equal(
            a.effects(x)[..., -3:], np.broadcast_to([1, 0, 1], (3, 2, 3))
        )
