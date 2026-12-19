import unittest

import numpy as np
import rtm_carry_online_budget_stream_horizon_uncertainty as m


class Uncertainty(unittest.TestCase):
    def test_rank(self):
        scores = np.array([[1, 1, 1, 3, 0, 2, 3, 3], [2, 1, 2, 1, 1, 2, 2, 2]])
        np.testing.assert_array_equal(m.dominance(scores), [1, 0, -1, 0])
        with self.assertRaises(ValueError):
            m.dominance(scores[:, :3])

    def test_doubt_and_error_probability_differ(self):
        # First dominates, while the second record is closer to probability 1/2.
        v = np.array([[[[[1.0, 0.5]]]], [[[[0.75, 0.5]]]]])
        s = np.array([[[58, 61]]])
        y = np.array([[[[[1.0, 3.0]]], [[[0.0, 2.0]]]]])
        g, d, q = m.compare(v, s, y)
        np.testing.assert_array_equal(q.ravel(), [0, 0, 1, 1, 1])
        np.testing.assert_array_equal(g[0, 0, 0] * 128, [1, 1, 3, 3, 3])
        np.testing.assert_array_equal(d[0, 0, 1] * 128, [0, 0, 2, 2, 2])
        np.testing.assert_array_equal(
            m.compare(1 - v, s, y)[2].ravel(), [0, 1, 1, 1, 1]
        )

    def test_symmetry(self):
        v = np.array([[[[[0.875, 0.25]]]], [[[[0.625, 0.25]]]]])
        s = np.array([[[58, 61]]])
        y = np.ones((1, 2, 1, 1, 2))
        np.testing.assert_array_equal(m.compare(v, s, y)[2].ravel(), [0, 0, 0, 0, 1])
