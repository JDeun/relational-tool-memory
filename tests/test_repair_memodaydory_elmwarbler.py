import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_elmwarbler as f


class Value(unittest.TestCase):
    def test_wrong(self):
        self.assertEqual(f.value(0, [1] * 4), Q(1, 2))

    def test_change(self):
        self.assertEqual(f.solve(Q(1, 4), False), [0] * 4)
