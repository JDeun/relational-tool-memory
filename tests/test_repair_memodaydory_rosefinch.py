"""Small reference calculations for a standard restricted to agreements."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_rosefinch as r


class TestRosefinch(unittest.TestCase):
    def test_condition_on_agreement(self):
        self.assertEqual(r.DISAGREE, (Q(7, 50), Q(23, 100)))
        self.assertEqual(r.posterior(1, 0), Q(86, 163))
        self.assertEqual(r.posterior(1, 1), Q(14, 37))
        for f in (Q(0), Q(1, 8)):
            self.assertEqual(r.pair(1, -1, -1, f), Q(7, 64))

    def test_test_time_decisions(self):
        self.assertEqual(r.decide(Q(73, 84), -1, -1), 1)
        self.assertEqual(r.decide(Q(7, 8), -1, -1), -1)
        self.assertEqual(r.accuracy(Q(1)), Q(27, 28) + Q(11, 896))
        self.assertEqual(r.accuracy(Q(0)), Q(27, 28))

    def test_one_check_is_not_enough(self):
        self.assertEqual(r.fixed(2, 1), r.Outcome(Q(1), Q(27, 14)))
        self.assertEqual(r.adaptive(2, Q(0), 1), r.Outcome(Q(0), Q(27, 14)))
        self.assertEqual(r.compare(2, Q(0), 2)["fixed"]["tests"], 0)
