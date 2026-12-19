"""R1618. Routing is local to the history, and unselected reads do not contribute."""

import unittest

import numpy as np
import rtm_carry_dual as study


class DualChecks(unittest.TestCase):
    def test_cutoff(self):
        before = np.array([[1.0, 0.5, 0.4], [1.0, 0.0, 0.1]])
        after = np.array([[0.0, 0.4, 0.6], [0.0, 0.9, 0.3]])
        a, c, l = study.route(before, after)
        np.testing.assert_array_equal(a, [[0, 1, 0], [0, 0, 0]])
        np.testing.assert_array_equal(c, [[0, 0, 1], [0, 1, 0]])
        np.testing.assert_array_equal(l, [[0, 0, 0], [0, 0, 1]])
        np.testing.assert_array_equal(a, study.route(before, 1 - after)[0])

    def test_single_read(self):
        flag = np.array([False, True, True, False])
        actual = study.combine(flag, [2, np.nan, np.nan, 4], [np.nan, 3, 8, np.nan])
        np.testing.assert_array_equal(actual, [2, 3, 8, 4])
