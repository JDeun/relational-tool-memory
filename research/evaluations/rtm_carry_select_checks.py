"""Exact threshold, no lookahead, and mutually exclusive writes."""

import unittest

import numpy as np
import rtm_carry_select as study


class SelectChecks(unittest.TestCase):
    def test_history(self):
        names = (*study.internal.MODELS, "bilinear", "linear")
        signals = {k: np.full((4, 3), i + 1.0) for i, k in enumerate(names)}
        p = np.array([0.0, 0.4999, 0.5, 0.99])
        rows, mask, lag = study.choose(p, signals)
        np.testing.assert_array_equal(mask, [0, 0, 1, 1])
        np.testing.assert_array_equal(lag, [0, 0, 0, 1])
        for j in range(3):
            selected, zero, linear, reverse, late, always, direct = rows.reshape(
                3, 7, 4, 3
            )[j, :, :, 0]
            np.testing.assert_array_equal(selected, [4, 4, j + 1, j + 1])
            np.testing.assert_array_equal(zero, [4, 4, 0, 0])
            np.testing.assert_array_equal(linear, [4, 4, 5, 5])
            np.testing.assert_array_equal(reverse, [j + 1, j + 1, 4, 4])
            np.testing.assert_array_equal(late, [4, 4, 4, j + 1])
            np.testing.assert_array_equal(always, j + 1)
            np.testing.assert_array_equal(direct, 4)
        p[2:] = 0
        other = study.choose(p, signals)[0]
        np.testing.assert_array_equal(rows[:, :2], other[:, :2])
