import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_weka as w


class Rule(unittest.TestCase):
    def test_zero(self):
        x = w.record(2, 3, 5, (1, 0, 0, 3), 1)
        self.assertTrue(x["safe"])
        self.assertEqual(x["loss"], F(0))
