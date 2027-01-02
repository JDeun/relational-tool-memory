from fractions import Fraction as Q
from unittest import TestCase

import rtm_repair_memodaydory_escolar as e


class Check(TestCase):
    def test_perfect(self):
        p = e.signals(Q(0), Q(0), Q(0))
        self.assertEqual(e.solve(Q(0), Q(1, 2), Q(0), Q(1, 16), p), ("0/1", Q(7, 16)))

    def test_equal_value_skips(self):
        p = e.signals(Q(0), Q(0), Q(0))
        self.assertEqual(e.solve(Q(0), Q(1, 2), Q(0), Q(1, 2), p), ("0", 0))

    def test_fixed_flip(self):
        p = e.signals(Q(1, 2), Q(1, 2), Q(1, 2))
        self.assertEqual(e.solve(Q(1), Q(0), Q(0), Q(1, 3), p), ("1", 1))

    def test_valid_mass(self):
        p = e.signals(Q(1, 3), Q(1, 7), Q(1, 5))
        self.assertEqual(list(map(sum, p)), [1, 1])
