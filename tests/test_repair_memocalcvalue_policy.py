import unittest
from fractions import Fraction

import numpy as np
import rtm_repair_memocalcvalue_policy as p


class Probes(unittest.TestCase):
    def test_partition(self):
        h = ("(2, 2)", "4")
        q = ("(4, 3)", "7", "12")
        v = p.valuation(h, "(5, 8)", q)
        self.assertEqual(v[:2], (Fraction(1, 2), Fraction(1, 2)))
        self.assertEqual(v[2:], (3, 3, 6))
        self.assertEqual(p.valuation(h, "(2, 2)", q)[0], 0)
        self.assertEqual(p.valuation(h, "(4, 3)", (q[0], q[2], q[1])), v)

    def test_missing(self):
        v = p.valuation(("(3, 5)", "997"), "(4, 6)", ("(7, 8)", "1", "2"))
        self.assertEqual(v[:2], (0, Fraction(1, 2)))

    def test_tie(self):
        a = np.full((64, 2), Fraction(1, 4), object)
        b = a.copy()
        b[1] = Fraction(1, 3)
        out = p.priority(a, b, np.zeros((2, 64, 2, 10)))
        np.testing.assert_array_equal(out[0, 0, 0, 0, 0], [-1, 0, -1, 0, 1])
