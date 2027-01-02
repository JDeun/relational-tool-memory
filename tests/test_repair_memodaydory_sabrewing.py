"""Hand checks for the calibration threshold and the initial action."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_sabrewing as s


class TestSabrewing(unittest.TestCase):
    def test_negative_pair_threshold(self):
        # In units 1/(64*28), the advantages for a negative vote
        # are 49-27 in I and 43-27*7 in II.
        self.assertEqual(s.critical_odds(), Q(146, 22))

    def test_strict_crossing(self):
        self.assertEqual(s.first_crossing(Q(1), Q(3, 2), Q(9, 4)), 3)
        self.assertEqual(s.first_crossing(Q(1), Q(3, 2), Q(2)), 2)

    def test_one_paid_check(self):
        row = s.compare(2, Q(1, 16), 1)
        self.assertFalse(row["buy_first"])
        self.assertEqual(row["fixed"]["tests"], 0)
        self.assertEqual(row["adaptive"]["hits"], Q(27, 14))
        self.assertEqual(row["oracle"]["net"] - row["never"]["net"], Q(11, 896))
