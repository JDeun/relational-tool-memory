import unittest
from fractions import Fraction

import rtm_repair_memodaydory_owlfinch as o


class Match(unittest.TestCase):
    def test_effect(self):
        self.assertEqual(o.effect(0, 1), Fraction(1, 2))
        self.assertEqual(o.effect(5, 1), Fraction(3, 4))
        self.assertEqual(o.effect(5, 2), 0)
