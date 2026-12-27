import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_mussel as m


class SmallChecks(unittest.TestCase):
    def test_clipping_and_noise(self):
        self.assertEqual(m.estimate([(1, -1)]), 0)
        self.assertEqual(m.estimate([(-1, -1)]), 1)
        self.assertEqual(m.estimate([(1, 1)] * 3 + [(1, -1)]), Q(8, 9))

    def test_repeat_does_not_measure_sharing(self):
        a, b = Q(1, 3), Q(2, 3)
        self.assertEqual(m.repeat_law(a, False), m.repeat_law(b, False))
        self.assertNotEqual(m.repeat_law(a, True), m.repeat_law(b, True))
        self.assertEqual(m.repeat_law(a, False)[1, 1], Q(25, 64))

    def test_stopping_and_sign_ties(self):
        self.assertFalse(m.choose(Q(13, 16)).buy)
        self.assertFalse(m.choose(Q(3, 16)).buy)
        self.assertEqual(m.choose(Q(1, 2)), m.Decision(True, 1))
        self.assertEqual(m.decide(Q(1), 1, -1), m.Decision(True, 1))

    def test_opposite_reports(self):
        self.assertEqual(m.decide(Q(0), 3, -1), m.Decision(False, -1))
        self.assertEqual(m.decide(Q(1), 3, -1), m.Decision(False, 1))
        self.assertEqual(m.decide(Q(1), -3, 1), m.Decision(False, -1))

    def test_receipts_and_cost(self):
        self.assertEqual(m.receipt(-1, (-1, 1)), -1)
        self.assertEqual(m.receipt(1, (-1, -1)), -1)
        self.assertEqual(m.Outcome(3, 2, 0, 0).net16, 46)
