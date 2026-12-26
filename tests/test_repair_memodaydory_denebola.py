import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_denebola as d


class Examples(unittest.TestCase):
    def test_forward(self):
        self.assertEqual(d.advance((3, 1), Q(1, 8)), (44, 20))
        self.assertEqual(d.advance((3, 1), Q(7, 8)), (20, 44))
        self.assertEqual(d.advance((3, 1), Q(1, 2)), (32, 32))

    def test_no_emission(self):
        self.assertEqual(d.advance((7, 1), 0), (112, 16))
        self.assertEqual(d.advance((7, 1), 1), (16, 112))

    def test_grid(self):
        for h in (Q(1, 3), -1, 2):
            with self.assertRaises(ValueError):
                d.advance((1, 1), h)

    def test_conditional(self):
        r = d.compare([(2, 1), (1, 2)], [(1, 2), (2, 1)])
        self.assertEqual(r["complement_posterior"], 2)
        self.assertEqual(r["equal_posterior"], 0)
        self.assertEqual(r["rate_accuracy"], Q(1, 2))

    def test_rate(self):
        a = [(2, 2), (1, 1)]
        b = [(1, 1), (2, 2)]
        r = d.compare(a, b)
        self.assertEqual(r["tv"], Q(1, 3))
        self.assertEqual(r["rate_accuracy"], Q(2, 3))
        self.assertEqual(r["equal_posterior"], 2)
        self.assertEqual(d.merge(a, b), [(3, 3), (3, 3)])

    def test_even_encoding(self):
        for mask in (2, 8, 32, 128):
            self.assertEqual(d.sp.encode(mask, d.MASKS["existing"]), 0)
            self.assertEqual(d.sp.encode(mask, d.MASKS["even"]), 0)
        self.assertEqual(d.sp.encode(64, d.MASKS["existing"]), 6)
