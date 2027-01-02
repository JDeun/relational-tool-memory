import unittest
from fractions import Fraction

import rtm_repair_smallmix_verify as v


class Verify(unittest.TestCase):
    def test_boundary(self):
        a = {"lower": "0", "upper": "1/100", "excluded": False}
        v.check(Fraction(0), Fraction(1, 100), a)
        a["excluded"] = True
        with self.assertRaises(ValueError):
            v.check(Fraction(0), Fraction(1, 100), a)
