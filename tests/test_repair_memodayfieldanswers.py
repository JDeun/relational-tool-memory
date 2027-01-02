"""Synthetic field counts and preregistered R9284 decision boundaries."""

import unittest

import numpy as np
from rtm_repair_memodayfieldanswers_score import fold, rules


class FieldAnswerRules(unittest.TestCase):
    def setUp(self):
        # Each required point estimate sits exactly at its inclusive limit.
        # The retained lower bound and all three diagnostics are negative.
        self.effect = np.array([1.0, -1.0, 24.0, 8.0, 8.0, 8.0, 8.0, -7.0, -9.0, -3.0])
        low = np.array([0.125, -2.0, 1.0, 0.5, 0.5, 0.5, 0.5, -10.0, -12.0, -7.0])
        self.ci = np.column_stack((low, self.effect + 1))

    def check_flags(self, effect, ci, transfer, candidate):
        result = rules(effect, ci)
        self.assertEqual(bool(result["transfer"]), transfer)
        self.assertEqual(bool(result["candidate"]), candidate)

    def test_inclusive_thresholds_and_secondary_contrasts(self):
        self.check_flags(self.effect, self.ci, True, True)

    def test_one_estimate_below_its_boundary(self):
        for j in range(7):
            with self.subTest(contrast=j):
                effect = self.effect.copy()
                effect[j] = np.nextafter(effect[j], -np.inf)
                self.check_flags(effect, self.ci, j >= 2, False)

    def test_strict_positive_lower_bounds(self):
        for j in (0, 2, 3, 4, 5, 6):
            for low in (-0.125, 0.0, 0.001):
                with self.subTest(contrast=j, low=low):
                    ci = self.ci.copy()
                    ci[j, 0] = low
                    self.check_flags(self.effect, ci, j != 0 or low > 0, low > 0)


class FieldAnswerCounts(unittest.TestCase):
    def test_wrong_sources_select_explicit_counts_per_field(self):
        # Source errors can improve a reader's answer, and an insensitive
        # reader has the same number of correct answers in all four cases.
        yes = np.array([[[12, 3]], [[9, 7]]])
        no = np.array([[[5, 10]], [[9, 7]]])
        wrong = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], bool).reshape(
            1, 1, 1, 4, 1, 2
        )
        actual = fold(wrong, yes, no)
        expected = np.array([[15, 22, 8, 15], [16, 16, 16, 16]]).reshape(1, 1, 1, 2, 4)
        np.testing.assert_array_equal(actual, expected)

    def test_fold_preserves_context_reader_and_strategy_axes(self):
        rng = np.random.default_rng(9284)
        wrong = rng.integers(2, size=(2, 3, 5, 4, 6, 3)).astype(bool)
        yes, no = rng.integers(17, size=(2, 2, 6, 3))
        expected = np.zeros((2, 3, 6, 2, 4), np.int64)
        for h, r, t, s, c, f in np.ndindex(wrong.shape):
            table = no if wrong[h, r, t, s, c, f] else yes
            expected[h, r, c, :, s] += table[:, c, f]
        actual = fold(wrong, yes, no)
        self.assertTrue(np.issubdtype(actual.dtype, np.integer))
        np.testing.assert_array_equal(actual, expected)
