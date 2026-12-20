import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_window as m


class Window(unittest.TestCase):
    def test_distributions(self):
        w = m.laws()
        self.assertEqual(w.shape, (2, 2, 257))
        mean = w @ np.arange(257)
        self.assertLess(mean[0, 0], mean[0, 1])
        self.assertGreater(mean[1, 0], mean[1, 1])
        np.testing.assert_allclose(w.sum(-1), 1)

    def test_identical_ranges(self):
        for p in (0.0, 0.1, 0.7, 1.0):
            a = np.convolve(m.binomial(4, p), m.binomial(5, p))
            np.testing.assert_allclose(a, m.binomial(9, p), atol=1e-12, rtol=0)

    def test_direction_and_unique(self):
        s = np.ones((4, 2, 3, 10, 7, 5))
        s[:, 0, 0, :, 0, 0] = 0.5
        s[:, 1, 1, :, 0, 0] = 0.5
        s[1, 1, 1, 1::5, 3, 0] = 0.5
        s[2, 1, 1, 2::5, 0, 0] = 1.0
        flags, gap = m.qualify(s, np.array([0, 0, 0, 1], bool))
        np.testing.assert_array_equal(
            flags, [[1, 1, 1, 1], [1, 1, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0]]
        )
        np.testing.assert_array_equal(gap[0, :, 1], [-0.5, 0.5])
