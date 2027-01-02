"""Limited analytic fixtures only; the full SAND population is not run here."""

import json
import unittest
from fractions import Fraction as F
from math import comb

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    import rtm_repair_memodaydory_sand as sand


@unittest.skipIf(np is None, "requires numpy")
class Sand(unittest.TestCase):
    def test_independent_rational_subset(self):
        self.assertEqual(sand.verify(), 12)

    def test_calibration_band_and_binomial_mass(self):
        self.assertEqual(sand.estimate(43, True), F(44, 98))
        self.assertEqual(sand.estimate(53, True), F(54, 98))
        for k in (44, 48, 52):
            self.assertEqual(sand.estimate(k, True), F(1, 2))
        with self.assertRaises(ValueError):
            sand.estimate(97, False)
        grid = sorted(
            {sand.estimate(k, False) for k in range(97)} | set(sand.reef.FIXED.values())
        )
        beliefs = sand._weights(F(1, 2), grid)
        midpoint = grid.index(F(1, 2))
        self.assertAlmostEqual(
            beliefs["neutral"][midpoint],
            sum(comb(96, k) for k in range(44, 53)) / 2**96,
        )
        self.assertAlmostEqual(beliefs["laplace"][midpoint], comb(96, 48) / 2**96)
        self.assertEqual(beliefs["ignore"][midpoint], 1)

    def test_tie_break_and_strict_budget(self):
        tab = np.zeros((1, 4, 5, 5))
        tab[..., 3] = 0.55
        tab[..., 4] = 0.21
        tab[0, 1:, :3, 3] = 0.65
        tab[0, 2:, 1:3, 4] = 0.17
        tab[0, 3, 2, 4] = 0.15
        self.assertEqual(sand.decide(tab, 0).tolist(), [[4, 0, 1, 2]])
        self.assertEqual(sand.decide(tab, 0.1).tolist(), [[4, 4, 4, 4]])

    def test_weighted_rates_keep_actual_outcome_law(self):
        # Isolate a single history. The three old convention positives
        # mean different things under the two alternative beliefs.
        cases = [((3, 0, 3, 3), (0, 1))]
        mass, tab = sand.tables(cases, (F(4, 5), F(1, 10)))
        weights = {
            "laplace": np.array([0.25, 0.75]),
            "neutral": np.array([1.0, 0.0]),
            "known": np.array([1.0, 0.0]),
            "ignore": np.array([0.0, 1.0]),
            "trust": np.array([0.0, 1.0]),
            "reverse": np.array([0.0, 1.0]),
        }
        normalized = mass / mass.sum(1, keepdims=True)
        policies = sand.rates(tab, normalized, 0, weights, sand.decide(tab, 0))
        self.assertGreater(policies["known"]["accuracy"], policies["trust"]["accuracy"])
        for key in ("brier", "calls", "accuracy"):
            self.assertAlmostEqual(
                policies["laplace"][key],
                0.25 * policies["known"][key] + 0.75 * policies["trust"][key],
            )
        result = sand.aggregate({"toy": policies})
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["overall"], result["bySignal"]["toy"])
