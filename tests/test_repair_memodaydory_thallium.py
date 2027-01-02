"""Small analytic controls for THALLIUM."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_thallium as t


class PairTests(unittest.TestCase):
    def test_n_is_not_a_label(self):
        prior = F(3, 4)
        mass = t.history(prior, 1, 1)
        self.assertEqual(mass, (F(3, 32), F(1, 32), F(3, 32), F(9, 32)))
        self.assertEqual(sum(mass[2:]) / sum(mass), prior)

    def test_count_multiplicity(self):
        self.assertEqual(sum(t.history(F(1, 2), 2, 1)), F(3, 8))

    def test_joint_map_is_not_the_product_of_marginal_hits(self):
        mass = (F(0), F(1, 2), F(1, 2), F(0))
        self.assertEqual(
            t.hits(mass),
            {"H": F(1, 2), "D": F(1, 2), "HD": 1, "joint": F(1, 2)},
        )

    def test_two_distinct_controls(self):
        mass = t.history(F(1, 2), 0, 0)
        expected = {"H": F(3, 4), "D": F(5, 6), "HD": F(2, 3), "joint": F(5, 8)}
        self.assertEqual(t.evaluate(mass, "PCC"), expected)
        self.assertEqual(t.evaluate(mass, "CPP"), expected)

    def test_policy_branches(self):
        mass = t.history(F(1, 2), 0, 0)
        # First P is fair. After minus another P has no mean information
        # gain in 0-1 loss, while after plus a C independently measures D.
        self.assertEqual(t.evaluate(mass, "PPC")["joint"], F(1, 2))

    def test_tie_order(self):
        self.assertEqual(t.FIXED, ("NN", "NP", "NC", "PP", "PC", "CC"))
        self.assertEqual(t.best({"NP": {"joint": 1}, "NC": {"joint": 1}}), "NP")
