import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_carrioncrow as t


class Shift(unittest.TestCase):
    def test_endpoints(self):
        self.assertEqual(t.change(1, 0, 1), (0, 1))
        self.assertEqual(t.change(1, 0, Q(1, 2)), (Q(1, 2), Q(1, 2)))
