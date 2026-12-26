"""Tests for dependent changes and the precommitted false-switch budget."""

import unittest
from fractions import Fraction

import numpy as np
from rtm_repair_fifth_check import maximum
from rtm_repair_fifth_confirm import recursion
from rtm_repair_fifth_depend import posterior
from rtm_repair_fifth_policy import risk
from rtm_repair_fifth_reference import tiny
from rtm_repair_fifth_switch import multinomial, rejection


class TestChange(unittest.TestCase):
    def test_rate_constraint(self):
        p = np.linspace(0, 1, 51)
        first = 0.125 + 0.375 * p
        for q in (0.0, 0.0625, 0.09765625, 0.125):
            v = posterior(p, q)
            np.testing.assert_allclose(first * v[:, 1], q, atol=1e-12)
            np.testing.assert_allclose(
                first * v[:, 1] + (1 - first) * v[:, 0], 0.625 - first
            )
        np.testing.assert_allclose(posterior(p, 1 / 16), risk(p))
        self.assertLess(
            posterior(np.array([0.5]), 0.125)[0, 0],
            posterior(np.array([0.5]), 0.125)[0, 1],
        )
        with self.assertRaises(ValueError):
            posterior(p, 0.126)

    def test_same_priority(self):
        prob = np.array([0.2, 0.4, 0.4])
        rank = np.array([3, 4, 4])
        loss = np.array([0.1, 0.15, 0.95])
        self.assertAlmostEqual(maximum(rank, prob, loss * prob), tiny(rank, prob, loss))

    def test_fractional_cutoff(self):
        weights = [Fraction(1, 5), Fraction(3, 10), Fraction(1, 2)]
        self.assertEqual(
            rejection([3, 3, 1], weights), [Fraction(1, 10), Fraction(1, 10), 0]
        )
        self.assertEqual(rejection([0, 2, 3], weights, Fraction(1)), [1, 1, 1])
        self.assertEqual(rejection([0, 2, 3], weights, Fraction(0)), [0, 0, 0])
        with self.assertRaises(ValueError):
            rejection([0, 2, 3], weights, Fraction(2))

    def test_count_law(self):
        for q in (0.0, 0.0625, 0.125):
            pmf = multinomial(q)
            self.assertEqual(sum(pmf.values()), 1)
            self.assertEqual(
                sum(k * w for (_, _, k), w in pmf.items()), 32 * Fraction(q)
            )
            by_step = recursion(32, q)
            for (i, _, k), weight in pmf.items():
                self.assertAlmostEqual(float(weight), by_step[i, k])
