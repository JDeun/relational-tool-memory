import unittest

import numpy as np
import rtm_carry_online_budget_stream_allocation as study


class TestAllocation(unittest.TestCase):
    def test_score_unchecked_member(self):
        # Third request is outside the window. The other two share a single check.
        y = np.array([1.0, 0.0, 0.0])
        first = np.array([0.5, 0.4, 0.6])
        both = np.array([0.9, 0.9, 0.2])
        gain = (first - y) ** 2 - (both - y) ** 2
        w = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.0]])
        sums = (w @ gain)[:, None, None, None, None]
        full, part = study.normalize(sums, w.sum(-1, keepdims=True), np.array([2.0]))
        np.testing.assert_allclose(full.ravel(), [0.12, -0.325, -0.1025])
        np.testing.assert_allclose(part, 2 * full)
        with self.assertRaises(ValueError):
            study.normalize(sums, w.sum(-1, keepdims=True), np.array([0.0]))

    def test_comparison_axes(self):
        b = np.arange(4 * 16 * 2 * 2 * 18).reshape(4, 16, 2, 2, 18)
        v = study.primary(b)
        self.assertEqual(v.shape, (16, 2, 2, 21))
        np.testing.assert_array_equal(v[..., :18], b[0])
        for i in range(1, 4):
            np.testing.assert_array_equal(v[..., 17 + i], b[i, ..., 0])
