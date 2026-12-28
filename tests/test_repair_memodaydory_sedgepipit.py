import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_sedgepipit as s


class Delivery(unittest.TestCase):
    def test_recover(self):
        self.assertEqual(s.combine("negative"), 1)
        self.assertEqual(s.combine("cancel"), Q(1, 2))

    def test_conditional(self):
        self.assertEqual(s.combine("positive"), Q(3, 8))
