import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_coalfish as c


class Extraction(unittest.TestCase):
    def test_partial_recovery(self):
        m = ((1, 1, 2), (0, 1, 2))
        self.assertEqual(c.rank(m), 2)
        self.assertEqual(c.extract(m, 0), (1, -1))
        self.assertIsNone(c.extract(m, 1))
        self.assertIsNone(c.extract(m, 2))
        self.assertEqual(c.extract(((0, 1), (1, 1), (2, 2)), 0), (-1, 1, 0))

    def test_nonorthogonal_columns(self):
        p = ((1, 2), (0, 1))
        u = c.extract(p, 0)
        self.assertEqual(tuple(c.dot(u, col) for col in zip(*p, strict=True)), (1, 0))
        v = (2, 3)
        after, before, w, offset, square = c.reduced(p, u, v, 0, F(1, 2), F(1, 2))
        self.assertEqual(after, c.output(p, u, (F(5, 2), 3), F(1, 2)))
        self.assertEqual(before, c.output(p, u, v, F(1, 2)))
        self.assertEqual((w, offset, square), (1, 0, 10))
        self.assertEqual(c.difference(after, before), 1)

    def test_radical_sign_and_drift(self):
        # sqrt(2)-1 lies between 2/5 and 1/2.
        after, before = (2, 2), (1, 1)
        self.assertEqual(c.difference(after, before, -F(2, 5)), 1)
        self.assertEqual(c.difference(after, before, -F(1, 2)), -1)
        self.assertEqual(c.difference(before, after, F(2, 5)), -1)
        self.assertEqual(c.difference((1, 4), (2, 4), F(1, 2)), 0)
        self.assertEqual(c.difference((-1, 2), (-2, 2)), 1)
        self.assertEqual(c.difference((1, 4), (-2, 4), -F(3, 2)), 0)
        self.assertRaises(ValueError, c.radical, 1, 0, 1, 1)

    def test_zero_regularizer(self):
        self.assertEqual(c.isolated_sign((2,), 0, 1, 0), 0)
        self.assertEqual(c.isolated_sign((2,), 0, -4, 0), -1)
        self.assertEqual(c.isolated_sign((2, 1), 0, 1, 0), 1)
        self.assertEqual(c.isolated_sign((2,), 0, 0, 1), 0)
        self.assertRaises(ValueError, c.isolated_sign, (2,), 0, -2, 0)
        self.assertRaises(ValueError, c.output, ((1,),), (1,), (0,), 0)

    def test_mixed_reader_reversal(self):
        w = ((1, 4),)
        old = c.output(w, (1,), (0, 1), F(1, 2))
        new = c.output(w, (1,), (4, 1), F(1, 2))
        self.assertEqual(c.exact(new) - c.exact(old), -F(4, 3))
        self.assertEqual(c.difference(new, old), -1)

    def test_margin_bound(self):
        lower = c.margin_squared(2, 0, 4, 2)
        self.assertGreater(lower, 0)
        self.assertLess(lower, F(4, 3) ** 2)
        self.assertLess(c.margin_squared(2, 80, 4, 2), lower)

    def test_rounded_sum_can_tie(self):
        step = F(1, 2**55)
        self.assertEqual(c.isolated_sign((1,), 0, step, 1), 1)
        self.assertEqual(float(1 + step), 1.0)
