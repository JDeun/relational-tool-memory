import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_lingcod as f


class TieBreaking(unittest.TestCase):
    def test_nonuniform_mass(self):
        self.assertEqual(f.posterior(Q(2, 3), Q(1, 5), Q(4, 5)), (Q(2, 5), Q(1, 3)))

    def test_uninformative(self):
        self.assertEqual(f.posterior(Q(1, 3), Q(1, 5), Q(1, 5)), (Q(1, 5), Q(1, 3)))

    def test_empty(self):
        with self.assertRaises(ValueError):
            f.posterior(Q(1, 3), Q(), Q())

    def test_tie_risk(self):
        rows = [
            {"tree": (1, 0, 2), "calls": 1, "tv": Q(1, 5), "second": Q(2, 3)},
            {"tree": (0, 0, 2), "calls": 2, "tv": Q(1, 5), "second": Q(5, 6)},
        ]
        pick = f.select(rows, "tv")
        self.assertEqual(pick["selected_loss"], Q(1, 6))
        self.assertTrue(pick["some_lossless"])
        self.assertFalse(pick["all_lossless"])
        self.assertEqual(f.select(rows, "second")["selected_loss"], 0)

    def test_lexical(self):
        rows = [{"tree": (i, 0, 0), "calls": 2, "second": Q(1)} for i in (2, 1)]
        self.assertEqual(f.select(rows, "ordered")["selected"], (1, 0, 0))
