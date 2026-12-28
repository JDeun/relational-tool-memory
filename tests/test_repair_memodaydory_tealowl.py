import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_tealowl as f


class TwoSensors(unittest.TestCase):
    def test_erasure(self):
        self.assertEqual(sum(f.law(-1)[0, 0]), Q(1, 16))

    def test_clamp(self):
        self.assertEqual(sum(f.law(-1, True)[1, 1]), 0)
