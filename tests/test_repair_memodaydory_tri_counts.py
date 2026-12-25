"""Independent spot checks only, outside the registered list."""

import unittest
from fractions import Fraction

from rtm_repair_memodaydory_tri_counts import joint, posterior, signed_sum
from rtm_repair_memodaydory_tri_oracle import oracle, risk


class Sums(unittest.TestCase):
    def test_sign(self):
        self.assertEqual(signed_sum(31, 7, 1), -1)
        self.assertEqual(signed_sum(31, 7, 2), -2)
        with self.assertRaises(ValueError):
            signed_sum(7, 2, 3)

    def test_exact(self):
        for n in (6, 8, 9):
            for w in ((2, 1, 1, 7), (0, 2, 0, 0), (0, 0, 2, 1)):
                args = n, 9, 1, 27, 11, 53, w
                t = joint(*args)
                self.assertEqual(t, oracle(*args))
                for first in (0, 1):
                    self.assertEqual(posterior(t, first), risk(t, first))

    def test_degenerate(self):
        result = joint(6, 9, 0, 0, 0, 0, (0, 0, 1, 0))
        self.assertEqual(result[0], Fraction(1, 2))
        self.assertEqual(result[7], Fraction(1, 2))
        self.assertEqual(posterior(result, 1), (1, 0))
        with self.assertRaises(ValueError):
            joint(6, 9, 1, 0, 0, 0, (0, 0, 0, 0))
