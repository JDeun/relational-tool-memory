"""Synthetic limits and feasibility certificates, with strict-boundary cases."""

import unittest
from fractions import Fraction as F

import numpy as np
import rtm_repair_oracle_verify as audit


class RoutingBound(unittest.TestCase):
    def check_gains(self, values):
        vector = list(map(F, values))
        result = audit.bound.certificate(vector)
        value = audit.best_by_total(vector)
        if result is None:
            self.assertIsNone(value)
        else:
            self.assertEqual(value, result[0])
        return result

    def test_mean(self):
        self.assertIsNone(self.check_gains(["0.009"] * 12))
        self.assertGreater(self.check_gains(["0.01"] * 12)[0], 0)

    def test_strict_se_boundary(self):
        self.assertEqual(
            self.check_gains(["0.045"] * 2 + ["0.015"] * 2 + [0] * 8)[0], 0
        )

    def test_only_three_positive(self):
        self.assertLess(self.check_gains(["0.6"] * 3 + [0] * 9)[0], 0)

    def test_interior_vertex(self):
        self.assertEqual(
            self.check_gains(["0.8"] * 3 + ["0.08"] * 2 + ["-0.08"] + [0] * 6),
            (F("0.6144"), F("0.4")),
        )

    def test_random_caps(self):
        rng = np.random.default_rng(6123)
        for n in (2, 3, 4, 12, 36):
            for _ in range(5):
                self.check_gains([F(int(t), 100) for t in rng.integers(-10, 21, n)])

    def test_tie_rule_and_fixed_site(self):
        p = np.full((1, 1, 8, 1, 4), 0.5)
        labels = np.array([[[True, False, False, False]]])
        site = np.array([[[[True, False, False, False]]]])
        z = audit.score.score(p, labels, site)
        self.assertEqual(z["matched"][0, 0, 0, 0], 1)
        self.assertEqual(z["after"][0, 0, 0, 0], 2)
        np.testing.assert_array_equal(z["minLoss"], 0.25)
        with self.assertRaises(ValueError):
            audit.score.score(p, labels, ~site)
