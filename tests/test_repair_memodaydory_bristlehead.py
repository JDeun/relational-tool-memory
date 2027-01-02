"""Small BRISTLEHEAD hand checks independent of the evaluation grid."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_bristlehead as b


class TestBristlehead(unittest.TestCase):
    def test_no_information(self):
        # Neither command is readable. J cancels by the equal C=+/- prior.
        neg, pos = b.weights((1,) * 6, (1,) * 4, 0, 0)
        self.assertEqual(pos, neg)
        self.assertEqual(pos + neg, 32 * 8**7 * (12**3 + 4**3))

    def test_no_auxiliary_signals(self):
        # Two primary observations have the same sign, posterior is 5/8.
        neg, pos = b.weights((1, 1, 1, -1, -1, -1), (-1,) * 4, 1, 0)
        self.assertEqual(Q(pos, neg + pos), Q(5, 8))

    def test_tie_preserves_only_decision(self):
        table = {"a": (Q(1, 2),), "b": (Q(2, 3),), "c": (Q(1, 4),)}
        out = b.summaries(table)
        self.assertEqual(out["binary"]["bits"], 1)
        self.assertEqual(out["posterior"]["bits"], 2)

    def test_late_choice(self):
        left = {str(k): (Q(k // 2),) for k in range(4)}
        right = {str(k): (Q(k % 2),) for k in range(4)}
        self.assertEqual(b.partition(left)["count"], 2)
        self.assertEqual(b.partition(right)["count"], 2)
        self.assertEqual(b.partition(b.combine({"a": left, "b": right}))["count"], 4)
