"""R7419. Small synthetic audit channels and reservoir checks."""

import unittest
from fractions import Fraction as F

import numpy as np
from rtm_repair_conflictaudit_counts import _allocation, _channel, _conditional


class ConflictAuditCounts(unittest.TestCase):
    def test_three_slot_sample_and_shortage_fallback(self):
        for priority, counts in enumerate(((1, 3, 4), (2, 4, 2), (4, 3, 1))):
            self.assertEqual(
                _allocation(3, 2, priority, F(1, 2)), [F(c, 8) for c in counts]
            )
        self.assertEqual(_allocation(3, 2, 0, F(0)), [1, 0, 0])
        self.assertEqual(_allocation(3, 2, 2, F(1)), [0, 0, 1])
        with self.assertRaises(ValueError):
            _allocation(3, 4, 0, F(1, 2))

    def test_condition_on_agreements_and_conflicts(self):
        h, q = F(4, 5), F(3, 5)
        conflict, (same, different) = _channel(h, q, F(0), F(9, 10))
        self.assertEqual(conflict, F(11, 25))
        self.assertEqual(same, F(11, 14))
        self.assertEqual(different, F(15, 22))
        self.assertEqual(
            _channel(q, h, F(0), F(9, 10)), (conflict, (same, 1 - different))
        )
        self.assertEqual(_channel(q, h, F(1), F(9, 10)), (conflict, (1, 0)))

    def test_majority_ties_and_no_information(self):
        channels = [((F(2, 3), F(3, 4)), (F(2, 3), F(1, 4)))]
        zero = _conditional(2, 0, channels)
        np.testing.assert_array_equal(zero, F(1, 2))
        two = _conditional(2, 2, channels)
        np.testing.assert_array_equal(two[0, 0], F(3, 4))
        np.testing.assert_array_equal(two[0, 1], F(1, 4))
        weights = _allocation(3, 2, 1, F(1, 2))
        combined = sum(p * _conditional(2, j, channels) for j, p in enumerate(weights))
        np.testing.assert_array_equal(combined[0, 0], F(11, 16))

    def test_agreement_distinguishes_copy_hypotheses(self):
        # Under either environment the agreement audit is informative about
        # copy bias only. One of three conflicts won by H favors the H
        # environment under the mixture exactly when the agreement also matches.
        channels = [
            ((F(1, 5), F(4, 5)), (F(1, 5), F(1, 5))),
            ((F(3, 5), F(2, 5)), (F(3, 5), F(1, 10))),
        ]
        scores = _conditional(4, 3, channels)
        for copy, env in np.ndindex(2, 2):
            a, p = channels[copy][env]
            majority = p**3 + 3 * p**2 * (1 - p)
            blind = majority + a * 3 * p * (1 - p) ** 2
            oracle = majority if copy == 0 else 1 - (1 - p) ** 3
            np.testing.assert_array_equal(scores[copy, env], [majority, blind, oracle])
