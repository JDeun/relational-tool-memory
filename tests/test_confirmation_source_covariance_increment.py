import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance_increment as g


class TestPartialRegression(unittest.TestCase):
    def setUp(self):
        gen = np.random.default_rng(5767)
        self.x = gen.normal(size=(41, 6, 5))
        self.z = gen.normal(size=self.x.shape)
        self.z[..., 1] = 0
        self.y = gen.normal(size=(41, 6))
        self.hist = np.maximum(-1, np.arange(41)[:, None] - np.arange(1, 33)[None, :])

    def test_zero_and_held_out(self):
        fit = g.fit(self.x, self.z, self.y, self.hist)
        np.testing.assert_array_equal(fit[:8], 0)
        np.testing.assert_array_equal(fit[:, :, 1, -1], 0)
        self.y[15:] *= -3
        self.z[15:] *= 2
        np.testing.assert_array_equal(
            fit[:16], g.fit(self.x, self.z, self.y, self.hist)[:16]
        )

    def test_identical_signals(self):
        a = g.fit(self.x, np.ones_like(self.z), self.y, self.hist)
        np.testing.assert_array_equal(a[:, :, 0, :], a[:, :, -1, :])

    def test_cutoff(self):
        self.hist[14, 0] = 14
        with self.assertRaises(ValueError):
            g.fit(self.x, self.z, self.y, self.hist)
