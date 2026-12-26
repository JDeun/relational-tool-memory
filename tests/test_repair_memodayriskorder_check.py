"""Synthetic boundary and conditional expectation tests for the mask audit."""

import unittest
from fractions import Fraction
from math import comb

import numpy as np
from rtm_repair_memodayriskorder_check import independent


def _conflicts():
    return sum(
        min(3, n) * comb(8, n) * (8 / 25) ** n * (17 / 25) ** (8 - n) for n in range(9)
    )


class RiskOrderTest(unittest.TestCase):
    def test_unchecked_random_and_budget(self):
        for p, q in (
            (0, 0),
            (0.125, 0.37),
            (0.5, 0.5),
            (Fraction(1, 3), Fraction(1, 4)),
        ):
            out = independent(p, q)
            self.assertEqual(out.shape, (6, 2))
            self.assertEqual(out.dtype, np.float64)
            self.assertAlmostEqual(out[0, 0], 6.4 - 2.4 * float(p))
            self.assertAlmostEqual(out[1, 0], 7 - 1.5 * float(p) - 3 * float(q))
            np.testing.assert_array_equal(out[:5, 1], [0, 3, 3, 3, 3])
            self.assertGreaterEqual(out[5, 0], out[:, 0].max() - 1e-14)

    def test_uniform_priority_within_changed_or_conflicting(self):
        # At p=0, a flagged order is no riskier than a stable order.
        # Condition on the number of stable conflicts. Four flagged orders
        # are always eligible and their mean risk equals one fifth.
        gain = sum(
            comb(4, j) * 0.32**j * 0.68 ** (4 - j) * 3 * (0.8 + 0.5 * j) / (4 + j)
            for j in range(5)
        )
        out = independent(0, 0)
        self.assertAlmostEqual(out[3, 0], 6.4 + gain)
        np.testing.assert_array_equal(out[2], out[4])
        np.testing.assert_array_equal(out[4], out[5])
        # At p=1/2 all eligible subjects have risk one half.
        flipped = independent(0.5, 0.19)
        np.testing.assert_array_equal(flipped[3], flipped[4])
        self.assertAlmostEqual(flipped[4, 0], 5.2 + 3 * 0.31)

    def test_conflict_first_and_ranked(self):
        p, q = 0.25, 0.2
        c = _conflicts()
        base = 6.4 - 2.4 * p
        flagged, stable = 19 / 68, 1 / 17
        out = independent(p, q)
        # By exchangeability half of the random agreement fillers are flagged.
        self.assertAlmostEqual(
            out[2, 0], base + c * (0.5 - q) + (3 - c) * ((flagged + stable) / 2 - q)
        )
        self.assertAlmostEqual(
            out[4, 0], base + c * (0.5 - q) + (3 - c) * (flagged - q)
        )
        np.testing.assert_array_equal(out[4], out[5])

    def test_strict_cutoffs_at_and_beside_rational_ties(self):
        for p, risk in ((0, Fraction(1, 17)), (Fraction(1, 4), Fraction(19, 68))):
            for q in (
                risk,
                float(risk),
                risk + Fraction(1, 10**25),
                np.nextafter(float(risk), 1),
            ):
                out = independent(p, q)
                self.assertAlmostEqual(out[5, 1], _conflicts())
            for q in (risk - Fraction(1, 10**25), np.nextafter(float(risk), 0)):
                self.assertEqual(independent(p, q)[5, 1], 3)
        for p in (0, 0.3, 0.5):
            out = independent(p, 0.5)
            np.testing.assert_array_equal(out[5], out[0])

    def test_invalid_probabilities(self):
        for bad in (-0.01, 0.501, np.nan, np.inf, True, None):
            for args in ((bad, 0.2), (0.1, bad)):
                with self.assertRaises(ValueError):
                    independent(*args)
