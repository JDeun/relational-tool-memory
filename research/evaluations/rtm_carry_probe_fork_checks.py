"""Check exclusions and segment boundaries independently of the target data."""

import unittest

import numpy as np
import rtm_carry_probe_fork_score as score


class ForkChecks(unittest.TestCase):
    def test_boundaries(self):
        steps = np.array([[2, 3, 5, 9, 10, 11, 12, 63], [0, 1, 2, 3, 4, 5, 6, 7]])
        hit, lag = score.windows(steps)
        np.testing.assert_array_equal(hit, lag == 0)
        np.testing.assert_array_equal(lag[0, :10], [-1, -1, 0, 0, 1, 0, 1, 2, 3, 0])
        np.testing.assert_array_equal(lag[:, -1], [0, 56])
        self.assertEqual(int((lag > 0).sum()), 110)

    def test_reject(self):
        for v in (6, 64, -1):
            with self.assertRaises(AssertionError):
                score.windows(np.array([[0, 1, 2, 3, 4, 5, 6, v]]))
