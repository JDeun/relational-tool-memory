"""Synthetic R5625 comparisons to full R5622 enumeration."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_carry_online_budget_confirmation_source_marginal as m


def naive(logits, law, estimates, weights):
    n = law[0]["n"]
    estimates = np.broadcast_to(estimates, (*logits.shape[:-1], len(weights)))
    result = np.zeros((*logits.shape[:2], 5))
    for j, probability in enumerate(weights):
        a = m.shift.forecast(logits, n, np.arange(n + 1), estimates[..., j : j + 1])
        scores, _ = m.shift.score(a, law)
        scores[..., 4] = 1 - scores[..., 4]
        result += probability * scores[..., :5]
    return result


class CalibratedSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.law = m.shift.population(7, Fraction(1, 7))
        cls.logits = np.broadcast_to(np.log([1.8, 0.2]), (2, 3, 5, 3, 2))

    def test_full_grid_and_broadcasted_bins(self):
        rng = np.random.default_rng(19)
        logits = rng.normal(size=self.logits.shape)
        w = np.array([0, 0.25, 0.15, 0.1, 0.5])
        for shape in [(5,), (2, 3, 1, 1, 5), (2, 3, 5, 3, 5)]:
            estimates = rng.random(shape) / 4
            got = m.marginal(logits, self.law, estimates, w)
            expected = naive(logits, self.law, estimates, w)
            np.testing.assert_allclose(got, expected, atol=1e-14, rtol=0)
            np.testing.assert_allclose(
                got[..., 0] - got[..., 1], self.law[0]["bayes"], atol=1e-14, rtol=0
            )

    def test_any_wrong_threshold_counts_each_bin_once(self):
        self.assertGreater(len(self.law[0]["required"]), 1)
        estimate = np.array([1 / 7, 0.25])
        weights = np.array([0.75, 0.25])
        result = m.marginal(self.logits, self.law, estimate, weights)
        self.assertEqual(result.shape, (2, 3, 5))
        np.testing.assert_array_equal(result[..., -1], 0.25)
        np.testing.assert_allclose(
            result, naive(self.logits, self.law, estimate, weights), atol=1e-14, rtol=0
        )

    def test_individual_flips_before_writer_mean(self):
        # Only one writer/rotation ever flips. The mean retains R everywhere.
        logits = np.zeros_like(self.logits)
        logits[:, :, 0, 0] = 4
        got = m.marginal(logits, self.law, 0.0, [1])
        mass = self.law[1][:, m.shift.CONFLICT].sum(-1)
        prob = mass[self.law[3]].sum() / mass.sum()
        np.testing.assert_allclose(got[..., 2], (1 - prob) / 15)
        np.testing.assert_allclose(got[..., 3], 14 * prob / 15)
        np.testing.assert_array_equal(got[..., 4], 1)

    def test_ties_and_exact_oracle(self):
        law = m.shift.population(1, Fraction(1, 7))
        ties = np.full_like(self.logits, np.log(3))
        scores = m.marginal(ties, law, 0.0, [1])
        np.testing.assert_array_equal(scores[..., 2:], 0)
        np.testing.assert_allclose(
            scores, naive(ties, law, 0.0, [1]), atol=1e-14, rtol=0
        )
        exact = m.marginal(self.logits, self.law, 1 / 7, [1])
        self.assertLess(exact[..., 1].max(), 1e-29)
        np.testing.assert_array_equal(exact[..., 2:], 0)

    def test_canceling_nonidentical_writer_decisions(self):
        # Unequal heads averaging within a rounding unit of 1/2 must use
        # exactly the R5622 reduction for each direction.
        law = m.shift.population(1, Fraction(1, 7))
        p = np.random.default_rng(234).uniform(0.38, 0.48, (64, 7))
        down = np.column_stack((p, 1 - p, np.full(len(p), 0.5)))
        a = 0.8 * (1 - down) / (0.8 - 0.6 * down)
        z = 2 * np.arctanh((a - 0.7) / 0.2)
        logits = np.repeat(z.reshape(-1, 1, 5, 3, 1), 2, axis=-1)
        np.testing.assert_allclose(
            m.marginal(logits, law, 0.0, [1]),
            naive(logits, law, 0.0, [1]),
            atol=1e-14,
            rtol=0,
        )

    def test_reject_invalid_calibration_and_population(self):
        for estimates, weights in (
            ([0.1, 0.2], [0.3, 0.6]),
            (0.25, [1.1, -0.1]),
            ([0.25, 0.1], [1]),
            (0.26, [1]),
            (np.nan, [1]),
        ):
            with self.assertRaises(ValueError):
                m.marginal(self.logits, self.law, estimates, weights)
        summary, mass, target, required = self.law
        for bad in (
            (summary | {"conflictMass": 0}, mass, target, required),
            (summary | {"bayes": 0}, mass, target, required),
            (summary, mass * 2, target, required),
            (summary, mass, target, ~required),
        ):
            with self.assertRaises(ValueError):
                m.marginal(self.logits, bad, 0.0, [1])
