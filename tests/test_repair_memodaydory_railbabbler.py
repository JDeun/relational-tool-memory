import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_railbabbler as r


class Rule(unittest.TestCase):
    def test_rules(self):
        a, b = F(3, 5), F(4, 5)
        self.assertEqual(r.rates(12, a, b), (a, a))
        self.assertEqual(r.rates(10, a, b), (b, 1 - b))
        self.assertEqual(r.rates(0, a, b), (F(1, 2), F(1, 2)))
