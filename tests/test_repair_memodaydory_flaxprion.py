import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_flaxprion as f


class Gain(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(f.gains([Q(1, 3)] * 3), [0, 0, Q(1, 3)])

    def test_priority(self):
        self.assertGreater(f.entropy(0.5), f.entropy(0.2))
