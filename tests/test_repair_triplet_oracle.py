"""Theoretical cross-checks for the two and three path latent enumeration."""

import unittest
from fractions import Fraction
from math import prod

import rtm_repair_bridge_oracle as bridge
import rtm_repair_triplet_oracle as oracle


class RepairTripletOracleTest(unittest.TestCase):
    def test_two_paths_reproduce_original(self):
        self.assertEqual(oracle.distribution(2), bridge.distribution())
        self.assertEqual(oracle.optimum(2), bridge.optimum())

    def test_three_path_parities(self):
        rows = oracle.distribution(3)
        self.assertEqual(len(rows), 512)
        self.assertEqual(sum(m for m, _ in rows.values()), 1)
        self.assertEqual(sum(m * p for m, p in rows.values()), Fraction(1, 2))
        bias = Fraction(9, 10)
        for history, (mass, p) in rows.items():
            signs = [prod(history[i : i + 3]) for i in (0, 3, 6)]
            plus = prod(1 + sign * bias**3 for sign in signs)
            minus = prod(1 - sign * bias**3 for sign in signs)
            self.assertIsInstance(mass, Fraction)
            self.assertIsInstance(p, Fraction)
            self.assertGreater(mass, 0)
            self.assertEqual(mass, (plus + minus) / 1024)
            self.assertEqual(2 * p - 1, bias * (plus - minus) / (plus + minus))
            self.assertEqual(rows[tuple(-s for s in history)], (mass, 1 - p))

    def test_optimal_purchase_when_three_paths_split(self):
        # Given the latent link, path errors are independent. A 2-1 split
        # has the same reliability as one path and justifies the probe.
        x = (1 + Fraction(9, 10) ** 3) / 2
        rate = 3 * x * (1 - x)
        error = rate / 10 + (x**3 + 19 * (1 - x) ** 3) / 20
        best = oracle.optimum(3)
        self.assertEqual(best, {"buy": rate, "error": error, "cost": error + rate / 25})
        self.assertLess(best["cost"], oracle.optimum(2)["cost"])

    def test_cached_mapping_not_mutable_across_calls(self):
        oracle.distribution(3).clear()
        oracle.optimum(3).clear()
        self.assertEqual(len(oracle.distribution(3)), 512)
        self.assertEqual(set(oracle.optimum(3)), {"buy", "error", "cost"})

    def test_requires_integer_path_count(self):
        for count in (0, 1, 4, "2", 3.0, True):
            for fn in (oracle.distribution, oracle.optimum):
                with self.subTest(count=count, fn=fn), self.assertRaises(ValueError):
                    fn(count)
