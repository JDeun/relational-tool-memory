"""KEDGE. Hand calculations, without sweeping distributions or policies."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_kedge as k


class KedgeTest(unittest.TestCase):
    def test_joint_and_individual_disagree(self):
        # (++,+-,-+,--) masses give a stronger marginal vote for ++ but
        # more conditional flip successes by predicting +- instead.
        rows = ((10, 4, 1, 5),) * 2
        keep = k.score(rows, ((1, 1),) * 2)
        flip = k.score(rows, ((1, -1),) * 2)
        self.assertEqual(
            (keep["individual"], flip["individual"]), (Q(25, 40), Q(23, 40))
        )
        self.assertEqual((keep["balanced"], flip["balanced"]), (Q(1, 3), Q(2, 5)))
        self.assertEqual((keep["joint"], flip["joint"]), (Q(1, 2), Q(1, 5)))

    def test_condition_on_global_mass(self):
        rows = ((5, 1, 1, 1), (1, 3, 3, 1))
        hit = k.score(rows, ((1, 1), (-1, 1)))
        self.assertEqual(
            (hit["hold"], hit["flip"], hit["balanced"]), (Q(5, 8), Q(3, 8), Q(1, 2))
        )

    def test_local_ties(self):
        row = (2, 2, 2, 2)
        totals = k.masses((row, row))
        self.assertEqual(k._local(row, totals, "individual"), set(k.OUTCOMES))
        self.assertEqual(k._local(row, totals, "balanced"), set(k.OUTCOMES))
        self.assertEqual(k._local(row, totals, "hold"), {(1, 1), (-1, -1)})

    def test_quantifiers(self):
        scores = {
            "a": {"hold": 0, "flip": 2},
            "b": {"hold": 2, "flip": 0},
            "c": {"hold": 1, "flip": 3},
            "d": {"hold": 3, "flip": 1},
        }
        result = k.comparisons(scores, {"individual": {"a", "b"}})
        self.assertTrue(result["eachIndividualOptimum"])
        self.assertFalse(result["oneRuleBeatsAllIndividualOptima"])
        self.assertFalse(result["withinIndividualOptima"])

    def test_even_votes_and_ridge_signs(self):
        self.assertEqual(k.ridge(((2, 2, 2, 2),) * 2), ((0, 0), (0, 0)))
        # Total flip and hold mass both eight. Each context has signed
        # output sums (4,0). Solve (16.1,8;8,8.1) w=(8,4).
        scores = k.ridge(((3, 3, 1, 1),) * 2)
        self.assertEqual(scores, ((Q(3280, 6641), 0), (Q(3320, 6641), 0)))
