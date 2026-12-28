import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_vesperowl as v


class Action(unittest.TestCase):
    def test_observed(self):
        self.assertEqual(v.update(-1, 1), [Q(5, 8), Q(7, 8)])
        self.assertEqual(v.update(0, 1), [Q(3, 4)] * 2)

    def test_symmetric(self):
        self.assertEqual(v.value(1, 1), v.value(-1, -1))
