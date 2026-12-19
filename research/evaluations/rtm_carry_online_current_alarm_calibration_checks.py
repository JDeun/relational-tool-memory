"""Check R2354 tie-breaking, first alarm, and paired standard error."""

import unittest

import numpy as np
import rtm_carry_online_current_alarm_calibration as cal


class Calibration(unittest.TestCase):
    def test_ties(self):
        g = np.zeros((210, 4))
        self.assertEqual(cal.choose(g)[-1], 0)
        g[[1, 2, 4, 5]] = 1
        self.assertEqual(cal.choose(g)[-1], 1)
        g[1] = 0
        self.assertEqual(cal.choose(g)[-1], 5)

    def test_penalty(self):
        g = np.zeros((210, 4))
        g[1, 0] = 8
        g[2] = 1
        mean, se, obj, i = cal.choose(g + np.arange(4))
        self.assertEqual(i, 2)
        np.testing.assert_allclose([mean[1], se[1], obj[1]], [2, 2, 0], atol=1e-14)

    def test_first_crossing(self):
        v = np.zeros((2, 9, 3, 4))
        v[0, :, 1:, 0] = 1
        p = np.full_like(v, 0.25)
        b = cal.basis(v, p, 0 * p)
        reward = np.broadcast_to(np.arange(4), (2, 9, 4))
        j, g, *_ = cal.search(b, np.full(v.shape[:-1], -0.5), reward)
        self.assertTrue((j[0] == 3).all())
        np.testing.assert_array_equal(j[-1, :, 0], [1, 3])
        np.testing.assert_allclose(g[-1], [1, 3])
