"""Synthetic checks of the R5622 frozen-head extrapolation."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_carry_online_budget_confirmation_source_shift as m


class ShiftedSource(unittest.TestCase):
    def test_inverse_all_old_keys_and_mismatch(self):
        rng = np.random.default_rng(7)
        logits = rng.normal(size=(2, 3, 5, 3, 2))
        d, n, k = np.array(m.KEYS).T
        z = logits @ np.stack([k, n - k])
        expected = 0.7 + 0.2 * (1 - 0.5 * d) * np.tanh(z / 2)
        recovered, error = m.recover(expected, m.KEYS)
        np.testing.assert_allclose(recovered, logits, atol=1e-13, rtol=0)
        self.assertLess(error, 1e-13)
        expected[..., -1] += 1e-6
        with self.assertRaises(ArithmeticError):
            m.recover(expected, m.KEYS)
        expected[..., m.KEYS.index((0, 1, 0))] = 0.9
        with self.assertRaises(ArithmeticError):
            m.recover(expected, m.KEYS)

    def test_analytic_head_recovers_exact_population(self):
        n, switch = 5, Fraction(1, 6)
        law = m.population(n, switch)
        logits = np.broadcast_to(np.log([1.8, 0.2]), (1, 1, 5, 3, 2))
        a = m.forecast(logits, n, np.arange(n + 1), float(switch))
        scores, means = m.score(a, law)
        brier, excess, false, missed, correct, residual = scores[0, 0]
        self.assertAlmostEqual(brier, law[0]["bayes"])
        self.assertLess(excess, 1e-29)
        self.assertEqual((false, missed, correct), (0, 0, 1))
        self.assertLess(residual, 1e-14)
        np.testing.assert_allclose(means.sum(-1), 1)
        wrong = m.forecast(logits, n, np.arange(n + 1), 0)
        shifted = m.score(wrong, law)[0]
        self.assertGreater(shifted[0, 0, 1], 0)
        self.assertAlmostEqual(shifted[0, 0, 0] - shifted[0, 0, 1], brier)

    def test_tie_and_individual_conflict_masses(self):
        law = m.population(5, Fraction(1, 6))
        summary, mass, _, required = law
        self.assertTrue(required.any() and (~required).any())
        a = np.full((1, 1, 5, 3, 6), 0.8)
        scores, mean = m.score(a, law)
        np.testing.assert_array_equal(mean, 0.5)
        weights = mass[:, m.CONFLICT].sum(1) / summary["conflictMass"]
        self.assertEqual(scores[0, 0, 2], 0)
        self.assertAlmostEqual(scores[0, 0, 3], weights[required].sum())
        self.assertEqual(scores[0, 0, 4], 0)
        a[0, 0, 1, 0] = 0.85
        mixed, _ = m.score(a, law)
        self.assertAlmostEqual(mixed[0, 0, 2], weights[~required].sum() / 15)
        self.assertAlmostEqual(mixed[0, 0, 3], 14 * weights[required].sum() / 15)
        other, _ = m.score(np.full_like(a, 0.85), law)
        self.assertAlmostEqual(
            mixed[0, 0, 0], (14 * scores[0, 0, 0] + other[0, 0, 0]) / 15
        )

    def test_repeat_intersection_strict_gates_and_failed_fit(self):
        scores = np.zeros((6, 10, len(m.ARMS), len(m.FIELDS)))
        scores[..., 0] = 0.14
        scores[:, :, 0, 0] = 0.12
        scores[..., m.FIELDS.index("transition")] = 1
        scores[1, 8, m.OFF, 0] = 0.12
        scores[2, 2, 0, m.FIELDS.index("transition")] = 0
        scores[3, 4, m.DIRECT, 0] = 0.12
        scores[4, 7, 2, 0] = 0.11
        failed = np.arange(6) == 5
        flags = m.qualify(scores, failed)
        np.testing.assert_array_equal(
            flags,
            [
                [1, 1, 1, 1, 1, 1],
                [0, 1, 0, 1, 0, 0],
                [1, 0, 0, 1, 0, 0],
                [1, 1, 1, 0, 0, 0],
                [1, 1, 1, 1, 1, 0],
                [0, 0, 0, 0, 0, 0],
            ],
        )
