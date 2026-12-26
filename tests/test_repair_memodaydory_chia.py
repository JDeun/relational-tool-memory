import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_chia as c


class TestPrior(unittest.TestCase):
    def test_prior(self):
        self.assertEqual(c.belief(0, 0), Q(1, 2))
        self.assertEqual(c.belief(1, 1), Q(19, 36))
        self.assertEqual(c.belief(0, 1), Q(13, 28))

    def test_monotone(self):
        self.assertLess(c.belief(1, 2), c.belief(2, 2))
        with self.assertRaises(ValueError):
            c.belief(3, 2)
