"""Check boundaries and the distinction between history and site counts."""

import unittest

import numpy as np
import rtm_age_audit_opportunity as study


class OpportunityChecks(unittest.TestCase):
    def test_intervals(self):
        ph = np.array([[1, 1, 1, 1, 3], [0, 2, 2, 4, 0], [0, 0, 0, 0, 0]])
        result = study.intervals(ph, np.array([1, 1, 0]), np.array([3, 1, 0]))
        self.assertEqual(
            result,
            {
                "beforeFirst": {"sites": 1, "histories": 1},
                "waiting": {"sites": 2, "histories": 1},
                "confirmed": {"sites": 3, "histories": 2},
            },
        )

    def test_bad_order(self):
        with self.assertRaises(AssertionError):
            study.intervals(np.zeros((2, 6)), np.array([3, 4]), np.array([2, 5]))
