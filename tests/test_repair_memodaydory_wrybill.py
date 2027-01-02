"""Small hand calculations distinct from the WRYBILL training grid."""

import unittest
from fractions import Fraction as F
from itertools import product
from math import prod

import rtm_repair_memodaydory_wrybill as w


class WrybillTest(unittest.TestCase):
    def test_copy_changes_inference(self):
        # A fair split of t=+/-1/2. Overall agreement 1/3 + (2/3)*(5/8).
        visible = w.reports(F(1, 2), F(1, 3), True)
        hidden = w.reports(F(1, 2), F(1, 3), False)
        self.assertEqual(visible[1, 1, True], (F(1, 6), F(1, 4)))
        self.assertEqual(visible[1, 1, False], (F(5, 24), F(2, 5)))
        self.assertEqual(hidden[1, 1, None], (F(3, 8), F(1, 3)))
        self.assertEqual(hidden[-1, 1, None], (F(1, 8), F(0)))
        self.assertNotIn((-1, 1, True), visible)

    def test_training_compression(self):
        h = (F(2, 3), F(1, 3), F())
        l = (F(1, 3), F(1, 3), F(1, 3))
        result = w.compressed(h, l, 3)
        for j, law in enumerate((h, l)):
            raw = [F()] * 5
            for signs in product(range(3), repeat=3):
                index = 4 if 2 in signs else signs.count(0)
                raw[index] += prod(law[i] for i in signs)
            self.assertEqual([row[j] for row in result], raw)
        self.assertEqual(result[-1], (0, F(19, 27)))

    def test_reply_and_ties(self):
        q = F(1, 2)
        self.assertEqual(w.decision(q, F(1, 32)), (False, (0, 0)))
        self.assertEqual(w.decision(q, F(-1, 3)), (True, (1, 0)))
        self.assertEqual(w.decision(F(4, 5), F(1, 3)), (False, (1, 1)))

    def test_paired(self):
        new = (True, (0, 1))
        ref = (False, (0, 0))
        scores = w.paired(F(1, 2), F(1, 3), new, ref)
        self.assertEqual(
            scores, (F(2, 3), 1, F(2, 3) - F(1, 64), F(1, 3), F(1, 6), 1, F(1, 2))
        )
        self.assertEqual(w.recover(F(1, 3), F(1, 9)), 3)
        self.assertEqual(w.recover(F(1, 3), F(1, 10)), 4)
        self.assertIsNone(w.recover(F(1, 3), F(0)))


if __name__ == "__main__":
    unittest.main()
