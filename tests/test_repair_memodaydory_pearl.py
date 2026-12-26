import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_pearl as p


class PearlTest(unittest.TestCase):
    def test_strict_boundary(self):
        self.assertIsNone(p.crossover(Q(0)))
        self.assertEqual(p.crossover(Q(1, 128)), 3)
        row = [(1, 64, [64, 65, 64])]
        tied = p.budget(row, 1, 128, 2)
        self.assertEqual(tied["adaptive_tie_skip"], 1)
        self.assertEqual(tied["adaptive"]["buy"], 0)
        self.assertEqual(tied["gate_only"]["edge"]["buy"], 0)
        self.assertEqual(p.budget(row, 1, 128, 3)["adaptive"]["gain"], Q(1, 384))

    def test_choice_and_mass(self):
        rows = [(1, 64, [68, 64, 64]), (2, 128, [128, 128, 134])]
        v = p.budget(rows, 3, 128, 1)
        self.assertEqual(v["best_gate_only"], "natural")
        self.assertEqual(v["best_mandatory"], "center")
        self.assertEqual(v["adaptive"]["buy"], 1)
        self.assertEqual(v["gate_only"]["center"]["buy"], Q(2, 3))
        self.assertEqual(v["adaptive_minus_gate"], Q(2, 384))
        self.assertEqual(v["gate_minus_mandatory"], Q(2, 384))

    def test_uninformative_design(self):
        # One deterministic one-world toy. No pair can reveal anything.
        law = (0, 0, 0, 1, 0, 0)
        rows = list(p.integer_rows("F", [(law, law, law)], 1, 0))
        self.assertEqual(rows, [(1, 127, [127] * 3)])
        v = p.summarize("F", rows, 1, 128)
        self.assertIsNone(v["mandatory_first_profitable"])
        self.assertIsNone(v["first_positive_purchase_mass"])
        self.assertTrue(all(row["adaptive"]["buy"] == 0 for row in v["rows"]))

    def test_zero_reuse(self):
        with self.assertRaises(ValueError):
            p.budget([], 1, 128, 0)
