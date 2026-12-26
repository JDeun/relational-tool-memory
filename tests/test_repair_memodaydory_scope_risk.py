"""Exact synthetic checks, with no fitted scores or panel outcomes."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_scope_risk as r


class TestRisk(unittest.TestCase):
    def test_population_enumeration(self):
        check = r.design()
        self.assertEqual(check["checked"], 36 * 2 * 2 * 9)
        self.assertEqual(check["minTrainingSeparation"], "108/6125")
        self.assertEqual(check["population"]["optimalAccuracy"], "86/105")
        self.assertEqual(check["population"]["knownFixedAccuracy"], "23/30")

    def test_uniform_bound(self):
        priors = [
            [(1 + a) / 7, (1 + b) / 7]
            for _ in range(8)
            for a in range(6)
            for b in range(6)
            if (a + b) % 2
            for _ in range(12)
        ]
        choices = "".join(
            str(int(min(b, 1 - b) > min(a, 1 - a) + 1e-14)) for a, b in priors
        )
        output = r.summarize(priors, choices, [0.5] * 1728, [0, 1] * 72)
        self.assertEqual(len(output), 6)
        for cell in output.values():
            self.assertAlmostEqual(cell["expectedAccuracy"], 983 / 1470)
            self.assertAlmostEqual(cell["expectedBrier"], 20431141 / 99849750)
            self.assertAlmostEqual(
                cell["choiceLoss"] + cell["floor"] + cell["readingLoss"],
                cell["expectedBrier"],
            )

    def test_matched_gate_only_costs_a_wrong_action(self):
        m = F(1, 7), F(3, 7)
        floor, loss, interpret = r.components(m, 1, F(1), 0)
        self.assertEqual(interpret, 0)
        self.assertEqual(loss + floor, m[1] * (1 - m[1]))
        self.assertEqual(r.components(m, 1, F(1), 1), (floor, 0, 0))
        self.assertEqual(
            r.integrate(m, 1, F(1), 0)[0], r.integrate(m, 1, F(1), 0, 1)[0]
        )

    def test_baseline_flips_decision_tie(self):
        # A is checked. Reading p is chosen for an exact tie when z=1.
        m = F(1, 7), F(6, 7)
        p = (F(1, 2) - F(2, 5)) / (F(6, 7) - F(2, 5))
        first = r.integrate(m, 0, p, 0)
        second = r.integrate(m, 0, p, 0, 1)
        self.assertEqual(first[0], second[0])
        self.assertNotEqual(first[1], second[1])

    def test_wrong_budget(self):
        with self.assertRaises(ValueError):
            r.summarize([], "", [], [])
