import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_velvetheron as m


class Shared(unittest.TestCase):
    def test_flip(self):
        self.assertEqual(m.decide((1, 1))[1], Q(7, 16))
        self.assertEqual(m.decide((1, 1), False)[1], Q(11, 17))

    def test_withdraw(self):
        self.assertEqual(m.decide((1, 0))[1], Q(4, 9))
        self.assertEqual(m.decide((1, -1))[1], Q(1, 2))
