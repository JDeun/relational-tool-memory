import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_dunlinbird as f


class Deadline(unittest.TestCase):
    def test_equal(self):
        t = f.cell(Q(1, 5), Q(1, 5))
        self.assertEqual(t["cancel"], t["plus"][1])

    def test_sign(self):
        t = f.cell(Q(2, 3), Q(1, 3))
        self.assertEqual(t["plus"], [0, Q(4, 5), 1])
