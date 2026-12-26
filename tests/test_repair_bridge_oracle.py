"""Cross-check the latent-bit enumeration using two disjoint path parities."""

import unittest
from fractions import Fraction
from itertools import product
from math import prod
from unittest.mock import patch

from rtm_repair_bridge_oracle import distribution, optimum


class RepairBridgeOracleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = distribution()

    def test_complete_joint_law(self):
        self.assertEqual(set(self.rows), set(product((-1, 1), repeat=6)))
        self.assertEqual(sum(m for m, _ in self.rows.values()), 1)
        self.assertEqual(sum(m * p for m, p in self.rows.values()), Fraction(1, 2))
        for m, p in self.rows.values():
            self.assertIsInstance(m, Fraction)
            self.assertIsInstance(p, Fraction)
            self.assertGreater(m, 0)
            self.assertTrue(0 < p < 1)

    def test_parity_identity_per_history(self):
        bias = Fraction(9, 10)
        for history, (mass, p) in self.rows.items():
            a = prod(history[:3])
            b = prod(history[3:])
            self.assertEqual(mass, (1 + a * b * bias**6) / 64)
            self.assertEqual(2 * p - 1, (a + b) * bias**4 / (1 + a * b * bias**6))
            negated = tuple(-bit for bit in history)
            self.assertEqual(self.rows[negated], (mass, 1 - p))

    def test_equal_cost_stops_for_either_report_direction(self):
        tied = {
            (1,) * 6: (Fraction(1, 2), Fraction(43, 50)),
            (-1,) * 6: (Fraction(1, 2), Fraction(7, 50)),
        }
        with patch("rtm_repair_bridge_oracle.distribution", return_value=tied):
            self.assertEqual(
                optimum(), {"buy": 0, "error": Fraction(7, 50), "cost": Fraction(7, 50)}
            )

    def test_cost_and_purchase_by_distinct_branch(self):
        # Equal path signs yield error below 0.1. Opposite signs yield
        # probability 0.5, so only those cases justify the extra fee.
        bias = Fraction(9, 10)
        buy = (1 - bias**6) / 2
        error = (1 - buy) / 2 - bias**4 / 2 + buy / 10
        result = optimum()
        self.assertEqual(result, {"buy": buy, "error": error, "cost": error + buy / 25})
        self.assertTrue(all(isinstance(x, Fraction) for x in result.values()))
        self.assertLess(result["cost"], Fraction(14, 100))
        self.assertLess(result["cost"], (1 - bias**4) / 2)
