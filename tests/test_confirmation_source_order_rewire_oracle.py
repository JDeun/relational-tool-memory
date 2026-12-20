import unittest
from fractions import Fraction

import numpy as np
from rtm_carry_online_budget_confirmation_source_order_rewire_oracle import oracle


class RewireOracle(unittest.TestCase):
    def test_known_links_and_perfect_scope_detection(self):
        for r in (0, 1):
            for coupled in (False, True):
                act, before, no, yes, risk = oracle(r, coupled)
                self.assertEqual(act, r)
                np.testing.assert_array_equal(before, np.eye(2)[r] / 2)
                np.testing.assert_array_equal(no, [0, 0])
                np.testing.assert_array_equal(yes, np.eye(2)[r])
                self.assertEqual(risk, 0.06)

    def test_independent_uniform_skips_and_coupled_uniform_checks_first(self):
        act, prior, no, yes, risk = oracle(0.5, False)
        self.assertEqual(act, -1)
        np.testing.assert_array_equal(prior, [0.25, 0.25])
        np.testing.assert_array_equal(no, prior)
        np.testing.assert_array_equal(yes, prior)
        self.assertAlmostEqual(risk, 3 / 8)
        act, prior, no, yes, risk = oracle(0.5, True)
        self.assertEqual(act, 0)
        np.testing.assert_array_equal(prior, [0.25, 0.25])
        np.testing.assert_allclose(no, [0, 1 / 3])
        np.testing.assert_array_equal(yes, [1, 0])
        self.assertAlmostEqual(risk, 1 / 6 + 0.06)

    def test_posteriors_with_equal_marginals_and_distinct_dependence(self):
        act, before, no, yes, risk = oracle(Fraction(1, 5), False)
        self.assertEqual(act, 0)
        np.testing.assert_allclose(before, [0.4, 0.1])
        np.testing.assert_allclose(no, [2 / 15, 1 / 30])
        np.testing.assert_allclose(yes, [0.8, 0.2])
        self.assertAlmostEqual(risk, 13 / 60 + 0.06)
        act, prior, no, yes, risk = oracle(np.float64(0.2), np.bool_(True))
        self.assertEqual(act, 0)
        np.testing.assert_array_equal(prior, before)
        np.testing.assert_allclose(no, [0, 1 / 6])
        np.testing.assert_array_equal(yes, [1, 0])
        self.assertAlmostEqual(risk, 1 / 12 + 0.06)

    def test_closed_form_risk_and_posterior_mass(self):
        for r in (0.07, 0.24, 0.365, 0.39, 0.46, 0.59, 0.632, 0.77, 0.94):
            u = np.array([1 - r, r])
            skip_risk = ((u / 2) * (1 - u / 2)).sum()
            for coupled in (False, True):
                if coupled:
                    # A positive response fixes both links. On a negative
                    # response only the other target can have changed.
                    costs = 0.06 + (1 - u) / (2 * (2 - u))
                else:
                    costs = 0.06 + skip_risk - (u @ u) * u / (4 * (2 - u))
                expected = np.r_[skip_risk, costs]
                act, before, no, yes, risk = oracle(r, coupled)
                self.assertEqual(act, int(expected.argmin()) - 1)
                self.assertAlmostEqual(risk, expected.min(), places=14)
                np.testing.assert_allclose(before, u / 2)
                prob = 0 if act == -1 else u[act] / 2
                np.testing.assert_allclose((1 - prob) * no + prob * yes, before)
                for vector in (before, no, yes):
                    self.assertEqual(vector.dtype, np.float64)
                    self.assertEqual(vector.shape, (2,))
                    self.assertTrue(np.all((0 <= vector) & (vector <= 1)))
                    self.assertLessEqual(vector.sum(), 1)

    def test_invalid_rate_or_coupling(self):
        for value in (-0.02, 1.01, True, np.nan, np.inf, "0.1", None):
            with self.assertRaises(ValueError):
                oracle(value, False)
        for flag in (None, "independent", 2):
            with self.assertRaises(TypeError):
                oracle(0.1, flag)
