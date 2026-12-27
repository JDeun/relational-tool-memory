"""Hand checks for the three SUNBIRD reads."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_sunbird as s


class Hand(unittest.TestCase):
    def test_axis(self):
        item = ((0, 1), (1, -1))
        stream = ((item, item, item),)
        self.assertEqual(s.forward(stream, 2), ((0, 0), (Q(7, 8), Q(-7, 8))))
        self.assertEqual(s.backward(stream, 2, 1), ((Q(7, 8), Q(-7, 8)), 1))
        self.assertEqual(s.project(stream, 0), (0, 0))

    def test_mixed(self):
        item = ((1, 1), (1, 1))
        stream = ((item, item),)
        self.assertEqual(s.backward(stream, 2, 0), ((Q(3, 8),) * 2, 2))
        self.assertEqual(s.project(stream, 0), (Q(7, 16),) * 2)
        self.assertFalse(s.trial(stream, 2, 0)["restricted"])

    def test_decay_order(self):
        a = ((0, 1), (1, 1))
        b = ((1, 0), (1, 1))
        stream = ((a,), (b,))
        self.assertEqual(s.forward(stream, 2), ((Q(1, 2),) * 2, (Q(3, 8),) * 2))
        self.assertEqual(s.backward(stream, 2, 1), ((Q(3, 8),) * 2, 1))
        self.assertEqual(s.project(stream, 1), (Q(3, 8),) * 2)

    def test_two_worlds(self):
        left, right = s.ambiguity()
        self.assertEqual(left[0], right[0])
        self.assertEqual(left[1][0], "-7/8")
        self.assertEqual(right[1][0], "7/8")
