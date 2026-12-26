import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_brass as b


class BrassTest(unittest.TestCase):
    def test_latent(self):
        self.assertEqual(b.shared_rate(Q(0), b.FLIP), Q(3, 4))
        self.assertEqual(b.shared_rate(Q(1), b.FLIP), Q(1, 4))
        self.assertEqual(b.shared_rate(Q(1, 2), b.FLIP), Q(1, 2))

    def test_one_flip(self):
        row = b.emit((0, 1, 1, 1), Q(0), b.FLIP)
        self.assertEqual(row[b.RECORDS.index((0, 1, 0, 0))], Q(1, 4))
        self.assertEqual(row[b.RECORDS.index((0, 0, 0, 1))], Q(3, 4))
        self.assertEqual(sum(row), 1)

    def test_fresh_actual_values(self):
        row = b.emit((1, 1, 1, 1), b.OUTER, 0)
        self.assertEqual(row[b.RECORDS.index((0, 0, 0, 0))], Q(49, 64))
        self.assertEqual(row[b.RECORDS.index((1, 1, 0, 0))], Q(7, 64))
        self.assertEqual(row[b.RECORDS.index((1, 1, 1, 1))], Q(1, 64))

    def test_tv(self):
        self.assertEqual(b.tv((Q(3, 4), Q(1, 4)), (Q(1, 4), Q(3, 4))), Q(1, 2))
        same = {"law": (Q(1, 2), Q(1, 2))}
        with self.assertRaises(ArithmeticError):
            b.witness([same, same], 0, 1, "law", "law")
