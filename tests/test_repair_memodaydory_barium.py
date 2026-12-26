import unittest
from fractions import Fraction as F
from itertools import product

import rtm_repair_memodaydory_barium as b


class TestBarium(unittest.TestCase):
    def test_balanced_n_and_cancelled_prior(self):
        # P=-1 cancels 3:1 prior odds. C=+1 leaves E[D]=2/3.
        self.assertEqual(
            b.means((0, -1, 1), ("none", 0), (2, 1, 1)),
            (F(3, 5), F(3, 8), F(2, 5), F(3, 4)),
        )

    def test_extra_swapped_source(self):
        self.assertEqual(
            b.means((0, -1, 1), ("P", 1), (0, 1, 1)),
            (F(9, 64), F(3, 8), F(3, 8), F(3, 4)),
        )

    def test_extra_calibration_and_ties(self):
        self.assertEqual(
            b.response((0, -1, 1), ("C", -1), (0, -1, -1), "signs"), (1, 1, 1, -1)
        )

    def test_order_and_toggle(self):
        a = (1, -1, 1, -1, -1, 1)
        c = (-1, 1, 1, -1, -1, 1)
        self.assertEqual(b.totals(a), b.totals(c))
        self.assertNotEqual(b.totals(b.toggle(a, 0)), b.totals(b.toggle(c, 0)))
        self.assertEqual(b.toggle(b.toggle(a, 2), 2), a)

    def test_refinement_with_two_edits(self):
        rows = tuple(product(b.SIGNS, repeat=3))
        counts, labels = b.refine({r: all(x == 1 for x in r) for r in rows})
        self.assertEqual(counts, [2, 5, 8])
        self.assertEqual(len(set(labels.values())), 8)

    def test_stable_partition(self):
        rows = tuple(product(b.SIGNS, repeat=2))
        self.assertEqual(b.refine({r: r[0] * r[1] for r in rows})[0], [2])


if __name__ == "__main__":
    unittest.main()
