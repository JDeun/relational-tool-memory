import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_chain as m


class Chain(unittest.TestCase):
    def test_crossed_sources(self):
        x = np.arange(8)[None, :]
        src, hz = m.pair(x, x + 10)
        np.testing.assert_array_equal(src, [[0, 6, 0, 6, 7]])
        np.testing.assert_array_equal(hz, [[10, 16, 16, 10, 17]])

    def test_joint(self):
        scores = np.ones((4, 4, 10, 7, 5))
        scores[:, -1, :, 0, 0] = 0.6
        scores[1, -1, 5, 0, 0] = 1.5
        scores[2, -1, 4::5, 3, 0] = 0.6
        flags, gain = m.qualify(scores, np.array([False, False, False, True]))
        np.testing.assert_array_equal(
            flags, [[1, 1, 1], [0, 0, 0], [1, 0, 0], [0, 0, 0]]
        )
        self.assertAlmostEqual(gain[1, 0], -0.05)

    def test_policy_dimension(self):
        with self.assertRaises(ValueError):
            m.qualify(np.ones((4, 4, 10, 6, 5)), np.zeros(4, bool))
