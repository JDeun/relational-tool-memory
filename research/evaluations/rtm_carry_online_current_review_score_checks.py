"""Cost accounting and review score orientation."""

import unittest

import numpy as np
import rtm_carry_online_current_review_score as s


class Costs(unittest.TestCase):
    def test_late_review_still_costs(self):
        raw = np.zeros((4, 2, 3, 128, 64))
        start = np.full((2, 384, 9), 64)
        start[0, :, 0] = 63
        cost = s.paid(raw, start)
        np.testing.assert_array_equal(cost[:, 1], 0)
        np.testing.assert_array_equal(cost[:, 0, :, :, :63], 0)
        np.testing.assert_allclose(
            cost[:, 0, :, :, -1], 0.5 * s.PRICE, rtol=0, atol=1e-16
        )

    def test_sensitivity(self):
        x = np.zeros((1, 8, 2, 2, 8))
        x[:, :, 0, 0, 5] = 0.2
        x[:, :, 1, 0, 5] = 0.85
        x[:, :, 0, 0, 7] = 0.3
        x[:, :, 1, 0, 7] = 0.5
        x[..., 1, 1] = 0.5
        x[..., 1, 5] = 0.6
        s0 = np.zeros((4, 1, 8, 2))
        out = s.select.value(x, np.full((1, 8), 0.7), s0)
        np.testing.assert_allclose(out[:4], 0.2 * 0.2**2, rtol=0, atol=1e-15)
        np.testing.assert_array_equal(out[4], 0.2)
        s0[0, ..., 0] = 1.0
        updated = s.select.value(x, np.full((1, 8), 0.7), s0)
        self.assertTrue((updated[0] < out[0]).all())
        np.testing.assert_array_equal(updated[1:], out[1:])
