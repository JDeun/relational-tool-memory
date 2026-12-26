import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_gypsum as g


class Gypsum(unittest.TestCase):
    def test_symmetric(self):
        self.assertEqual(g.terms(11, 0, Q(1, 8), True), g.terms(53, 1, Q(1, 8), True))

    def test_independent(self):
        self.assertEqual(g.terms(42, 0, Q(3, 4), True), g.terms(42, 1, Q(3, 4), True))

    def test_full(self):
        self.assertEqual(g.terms(56, 1, Q(3, 4), False), (Q(-3, 4), Q(3, 4)))

    def test_zero(self):
        self.assertEqual(g.terms(32, 0, Q(1, 8), True), (0, Q(1, 16)))

    def test_limits(self):
        first = iter(g.conditions())
        self.assertEqual(next(first), ("fixed", 0, 3))
        self.assertEqual(next(first), ("blind", 0, 0))
