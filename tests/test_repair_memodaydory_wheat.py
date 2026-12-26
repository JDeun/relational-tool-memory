import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_wheat as w


class Risk(unittest.TestCase):
    def test_mean(self):
        a = [{"p": [0, "1/2", 1]}, {"p": [1, 0, 0]}]
        self.assertEqual(w.risk(a, (1, 0, 0), "p"), [Q(1, 2), Q(1, 8), Q(1, 2)])

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            w.evaluate({1: [[{"p": [1, 1, 1]}]]})
