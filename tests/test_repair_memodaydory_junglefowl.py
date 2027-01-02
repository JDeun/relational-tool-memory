import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_junglefowl as j


class Conditional(unittest.TestCase):
    def test_balanced(self):
        a = F(1, 3)
        p = j.law(a, F(1, 5), F(2, 5), (0, 3))
        self.assertEqual(j.estimate(p)[1][0, 3], (F(1, 5), F(2, 5)))
        self.assertEqual(j.estimate(p)[1][2, 3], (0, 0))
