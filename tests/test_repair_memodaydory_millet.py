import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_millet as m


class TestMillet(unittest.TestCase):
    def test_cost(self):
        a = m.summarize([[(1, 0, 0, 1)], [(0, 0, 0, 0)]], 32)
        self.assertEqual(a["calibration_calls"], 192)
        self.assertEqual(a["after"][1000], Q(497, 1000))

    def test_weight_by_group(self):
        a = m.summarize([[(Q(1, 4),)] * 3, [(Q(3, 4),)]], 0)
        self.assertEqual(a["mean"], [Q(1, 2)])
