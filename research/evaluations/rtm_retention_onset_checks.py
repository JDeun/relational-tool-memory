"""Validate the constrained quadratic optimum and onset timing."""

import unittest

import numpy as np
import rtm_retention_onset as onset


class OnsetChecks(unittest.TestCase):
    def test_temporal_reset(self):
        x = onset.policies(np.array([[0.4, 0.7, 0.7, 0.2], [0.1, 0.3, 0.5, 0.5]]))
        np.testing.assert_allclose(x["rise"], [[0.4, 0.3, 0, 0], [0.1, 0.2, 0.2, 0]])
        np.testing.assert_allclose(x["fall"], [[0, 0, 0, 0.5], [0, 0, 0, 0]])

    def test_box(self):
        a, b = np.eye(2)
        for r, expected in (
            ([0.1, 0.6], [0.1, 0.6]),
            ([-0.3, 0.2], [0, 0.2]),
            ([1.5, 2.0], [1, 1]),
        ):
            result = onset.solve(np.array(r), a, b)
            np.testing.assert_allclose(result["riseCarry"], expected)
        for x, y in ((a, a), (0 * a, a), (0 * a, 0 * a)):
            result = onset.solve(0.5 * a, x, y)
            self.assertAlmostEqual(result["gain"], 0.125 if y.any() else 0.0)
