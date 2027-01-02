import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_shearbill as r


class Intervention(unittest.TestCase):
    def test_single(self):
        args = (F(1), F(-1), F(1))
        self.assertEqual(r.moments(r.law(*args), r.law(*args, True)), (1, -1, 1, 1, 0))
        self.assertEqual(r.compressed((-1, 1, 1), 1, -1, F(1)), 1)
