import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_reedbunting as m


class Shared(unittest.TestCase):
    def test_joint(self):
        self.assertEqual(m.flat([1, 1, 1, 1]), Q(9, 80))
        self.assertEqual(m.flat([1, 1]), Q(1, 4))

    def test_decision(self):
        self.assertEqual(m.study()["next"], [Q(93, 184), Q(421, 848)])
