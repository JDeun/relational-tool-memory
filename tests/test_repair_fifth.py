"""Checks for the shared second-inspection budget and posterior priority."""

import unittest

import numpy as np
from rtm_repair_fifth_detail import assess
from rtm_repair_fifth_policy import risk
from rtm_repair_fifth_reference import tiny
from rtm_repair_fifth_score import inclusion


class TestFifth(unittest.TestCase):
    def test_inclusion_handles_ties_and_zero_mass(self):
        p = np.array([0.2, 0.25, 0, 0.55])
        rank = np.array([3, 1, 0, 3])
        out = inclusion(rank, p)
        self.assertEqual(out[0], out[3])
        self.assertAlmostEqual(out @ p, 0.25)
        self.assertAlmostEqual(out[1], 0.25**3 / 4)
        loss = np.array([0.1, 0.4, 0.8, 0.3])
        self.assertAlmostEqual(1 - (p * (1 - out)) @ loss, tiny(rank, p, loss))
        np.testing.assert_allclose(inclusion(np.ones(4), p), 0.25)

    def test_conditioning_and_total_probability(self):
        x = np.linspace(0, 1, 100)
        r = risk(x)
        p = 0.125 + 0.375 * x
        np.testing.assert_allclose((1 - p) * r[:, 0] + p * r[:, 1], 0.625 - p)
        np.testing.assert_allclose(r[[0, -1]], [[0.5, 0.5], [0.125, 0.125]])
        self.assertTrue((r[:, 0] >= r[:, 1]).all())
        for invalid in (-1, 2, np.nan):
            with self.assertRaises(ValueError):
                risk(invalid)

    def test_invalid_distribution(self):
        for mass in (np.array([0.1, 0.1]), np.array([1.1, -0.1])):
            with self.assertRaises(ValueError):
                inclusion(np.array([0.0, 1.0]), mass)

    def test_identical_first_choice_direct_comparison(self):
        rates = np.full((1, 1, 10, 8, 3), 0.73)
        rates[:, :, 0, 4] = 0.78
        self.assertTrue(assess(rates)["distinct"].all())
        rates[:, :, 0, 5] = 0.79
        d = assess(rates)
        self.assertTrue(d["passed"].all())
        self.assertFalse(d["distinct"].any())
        rates[:, :, 0, 2] = 0.781
        self.assertFalse(assess(rates)["passed"].any())
