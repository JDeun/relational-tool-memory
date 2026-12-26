import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_pelican as p


class PelicanTest(unittest.TestCase):
    def test_counts_include_multiplicity_and_anticorrelation(self):
        den, rows = p.likelihoods(((2, 1, 3),))
        self.assertEqual(den, 18)
        self.assertEqual(rows[(1,)], (4, 4))
        self.assertEqual(rows[(2,)], (4, 1))

    def test_zero_scores_count_as_positive(self):
        self.assertEqual(p.label((-2, 0, 1)), "-++")
        self.assertEqual(p.affine((((2, -1), 3),), (-1, 4)), (-3,))
        self.assertEqual([p.cap(d) for d in range(4)], [1, 4, 7, 8])

    def test_mean_and_joint_objectives_distinct(self):
        one, all_three = p.payoffs(((1, 3), (3, 1), (1, 1)))
        i = p.NAMES.index("+--")
        self.assertEqual(one[i], 3 * 4 * 2 + 3 * 4 * 2 + 1 * 4 * 4)
        self.assertEqual(all_three[i], 9)

    def test_perfect_reports_with_seven_codes(self):
        out = p.evaluate(((1, 1, 1),))
        self.assertEqual(out["bayes"]["individual"], 1)
        bound = out["by_rank"]["2"]
        self.assertEqual(bound["joint"]["upper"], Q(7, 8))
        self.assertEqual(bound["individual"]["upper"], Q(23, 24))
        self.assertEqual(bound["sets"], 254)
        self.assertEqual(len(bound["joint"]["maximizers"]), 8)

    def test_no_evidence_even_with_every_code(self):
        out = p.evaluate(((1, 1, 2),))
        self.assertEqual(out["bayes"], {"individual": Q(1, 2), "joint": Q(1, 8)})
        self.assertEqual(len(out["by_rank"]["1"]["individual"]["maximizers"]), 162)
