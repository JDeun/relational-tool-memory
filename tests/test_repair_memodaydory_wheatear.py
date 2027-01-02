"""Small hand checks independent of the WHEATEAR grid."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_wheatear as w


class WheatearTest(unittest.TestCase):
    def test_sparse_cross_terms(self):
        rows = [(F(1, 2), {0: 3, 1: 1}), (F(1, 3), {2: 7})]
        # 1/2 * (1 + 3*2 + 1*3)^2 plus a disjoint constant of 1/3.
        result = w.compact(rows, {0: 2, 1: 3})
        self.assertEqual(result["original"], F(151, 3))
        self.assertEqual(result["factored"], F(151, 3))
        self.assertEqual(result["nonzero"], 8)

    def test_overlapping_support(self):
        rows = [(F(1, 3), {2: 2, 3: 3}), (F(1, 4), {2: 1, 3: 4})]
        result = w.compact(rows, {2: F(1, 2)})
        self.assertEqual(result["factored"], F(4, 3) + F(9, 16))
        self.assertEqual(result["nonzero"], 6)

    def test_recurrence(self):
        rec = w.recurrent(3, 4)
        self.assertEqual(rec["matrix"], 324)
        # Four independent expansions visit 6, 18, 30, 42 terms.
        self.assertEqual(rec["expansion"], (6 + 18 + 30 + 42) * 6 + 18 * 3 + 12 * 3)
        self.assertEqual(rec["conv"], 336)
        self.assertEqual(rec["matrixState"], 9)
        self.assertEqual(rec["expansionState"], 72)

    def test_one_miss(self):
        base = w.ledger(3, 4, 5, False)
        self.assertEqual(base, {"multiplications": 660, "bytes": 1184})
        retained = w.ledger(3, 4, 5, True)
        self.assertEqual(retained["multiplications"] - 660, 3072 * 28)
        self.assertEqual(retained["bytes"] - 1184, 4 * 3072 * 28)

    def test_strict_boundary(self):
        same = {"multiplications": 330, "bytes": 1184}
        self.assertEqual(w.limits(3, False, same, 2), {"maxLength": 3, "maxTypes": 4})
        trial = w.compare(w.ledger(3, 4, 5, False), same, 2)
        self.assertFalse(trial["both"])
        self.assertEqual(trial["fallbackBelow"], 0)
        self.assertFalse(trial["fallbackLessStorage"])
        smaller = w.compare(w.ledger(3, 2, 3, False), same, 2)
        self.assertTrue(smaller["both"])
        self.assertEqual(smaller["fallbackBelow"], F(1, 2))
        self.assertFalse(smaller["fallbackLessStorage"])
        self.assertEqual(smaller["fallbackBytes"], 960 + 1184)


if __name__ == "__main__":
    unittest.main()
