"""Synthetic action bounds and per-reader cost contrasts, without model or SQL."""

import unittest

import numpy as np
import rtm_repair_memodayspancap_data as d
import rtm_repair_memodayspancap_measure as m
import rtm_repair_memodayspancap_score as score


class OmissionTest(unittest.TestCase):
    def test_ties_are_indivisible_even_after_rounding(self):
        # Either expensive branch fits alone. Together they exceed the budget.
        bounds = np.array([2 + 2e-13, 1, 0, 2, 0.125])
        mass = np.array([0.25, 0.25, 0.125, 0.25, 0.125])
        allowed = np.array([True, True, True, True, False])
        expected = np.array([False, True, True, False, False])
        for order in (np.arange(5), np.array([4, 3, 2, 0, 1])):
            omit, cost, probability = m.omissions(
                bounds[order], mass[order], allowed[order]
            )
            np.testing.assert_array_equal(omit, expected[order])
            self.assertEqual(cost, 0.25)
            self.assertEqual(probability, 0.375)

    def test_budget_inclusive_and_ineligible_mass_not_charged(self):
        mass = np.array([0.25, 0.25, 0.375, 0.125])
        allowed = np.array([True, True, False, True])
        omit, cost, probability = m.omissions(np.array([2, 1, 0.5, 2]), mass, allowed)
        np.testing.assert_array_equal(omit, allowed)
        self.assertEqual(cost, 1)
        self.assertEqual(probability, 0.625)
        omit, cost, probability = m.omissions(np.zeros(4), mass, np.zeros(4, bool))
        self.assertFalse(omit.any())
        self.assertEqual((cost, probability), (0, 0))

    def test_invalid_budgets_are_rejected(self):
        for bounds, mass, allowed in (
            ([1, 1], [0.6, 0.5], [True, True]),
            ([1, 1], [-0.5, 1.5], [True, True]),
            ([1, 1], [np.nan, 0.5], [True, True]),
            ([np.inf, 1], [0.5, 0.5], [True, True]),
            ([-0.01, 1], [0.5, 0.5], [True, False]),
            ([1], [0.5, 0.5], [True, True]),
            ([1, 1], [0.5, 0.5], [True]),
            ([[1, 1]], [[0.5, 0.5]], [[True, True]]),
        ):
            with (
                self.subTest(bounds=bounds, mass=mass, allowed=allowed),
                self.assertRaises(ValueError),
            ):
                m.omissions(np.array(bounds), np.array(mass), np.array(allowed))


class ActionCostTest(unittest.TestCase):
    def test_sensitivity_groups_languages_and_separates_readers(self):
        pred = np.zeros((2, 2, 64, 4), np.int8)
        pred[0, 0, 2, 0] = 1
        pred[0, 1, 3, 1:3] = 1
        pred[0, :, 4, 0] = 1
        pred[1, 1, -2:] = 1
        expected = np.zeros((2, 32), int)
        expected[0, 1] = 6
        expected[1, 31] = 16
        np.testing.assert_array_equal(d.sensitivity(pred), expected)
        np.testing.assert_array_equal(d.sensitivity(pred[:, ::-1]), expected)
        with self.assertRaises(ValueError):
            d.sensitivity(pred[:, :, :-1])
        pred[0, 0, 0, 0] = 2
        with self.assertRaises(ValueError):
            d.sensitivity(pred)

    def test_effects_use_own_hits_and_separate_time_and_site_savings(self):
        # Rows are policies. Columns are calls, sites, wall, CPU and two hit counts.
        summary = np.array(
            [
                [3, 8, 25, 16, 120, 80],
                [4, 9, 40, 20, 320, 400],
                [3.5, 8.5, 35, 19, 300, 350],
                [3, 8.5, 30, 18, 318, 300],
                [3.75, 8.25, 42, 15, 325, 401],
            ]
        )
        expected = np.array(
            [
                [0.25, 0.25, 0.1, 1 / 7, 2, 1 / 18],
                [0.0625, -0.05, 0.25, -1 / 14, -1, 1 / 12],
            ]
        )
        np.testing.assert_allclose(score.effects(summary), expected)
        batch = np.stack([summary, summary * 2])
        doubled = expected.copy()
        doubled[:, 4] *= 2
        np.testing.assert_allclose(score.effects(batch), [expected, doubled])


if __name__ == "__main__":
    unittest.main()
