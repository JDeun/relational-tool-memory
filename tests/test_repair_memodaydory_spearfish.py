import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_spearfish as f


class Spearfish(unittest.TestCase):
    def test_decoder_can_invert(self):
        rows = ((3, 1), (5, 1), (1, 3))
        self.assertEqual(f.decode(rows, (0, 0, 1)), (11, {0: -1, 1: 1}))

    def test_tie_is_positive(self):
        self.assertEqual(f.decode(((4, 1), (1, 4)), (0, 0)), (5, {0: 1}))

    def test_opposed_balance(self):
        row = f.formula(Q(1, 3), Q(1, 4), Q(1, 6), Q(5, 6))
        self.assertEqual(row["direction"], "tie")
        self.assertEqual(row["fixed"], row["one"])
        self.assertGreater(row["full"], row["one"])

    def test_same_polarity_strength(self):
        args = Q(2, 7), Q(3, 5), Q(1, 9), Q(4, 9)
        self.assertEqual(f.formula(*args), f.formula(*args[:2], Q(8, 9), Q(5, 9)))
