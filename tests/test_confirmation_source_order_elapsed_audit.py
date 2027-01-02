import unittest
from itertools import product
from math import exp

import numpy as np
from rtm_carry_online_budget_confirmation_source_order_elapsed_audit import audit


def sequential(d, e, kappa, observed):
    """Independent reference using normalized two-state Bayes updates."""
    evidence = 1.0
    p = 0.5
    for elapsed, error, match in zip(d, e, observed, strict=True):
        weight = p * (1 - error if match else error)
        normalizer = weight + 0.5 * (1 - p)
        evidence *= normalizer
        p = weight / normalizer
        p = 0.5 + (p - 0.5) * exp(-2 * kappa * elapsed)
    return evidence, p


class ElapsedAudit(unittest.TestCase):
    def test_all_patterns_against_sequential_reference(self):
        rng = np.random.default_rng(27)
        d, e = rng.random((15, 3)) * 5, rng.random((15, 3))
        for kappa in (0.0, 0.22, 1.0):
            law, posterior = audit(d, e, kappa)
            self.assertEqual(law.shape, (15, 8))
            self.assertEqual(posterior.shape, (15, 8))
            self.assertEqual(law.dtype, np.float64)
            self.assertEqual(posterior.dtype, np.float64)
            for i, (gap, error) in enumerate(zip(d, e, strict=True)):
                reference = [
                    sequential(gap, error, kappa, pattern)
                    for pattern in product((0, 1), repeat=3)
                ]
                np.testing.assert_allclose(
                    law[i], np.array(reference)[:, 0], atol=1e-14, rtol=0
                )
                np.testing.assert_allclose(
                    posterior[i], np.array(reference)[:, 1], atol=1e-14, rtol=0
                )

    def test_constant_state_and_deterministic_inversions(self):
        d = np.zeros((2, 3))
        e = np.array([[0, 0, 0], [1, 0, 1]])
        law, posterior = audit(d, e, 1)
        expected = np.full((2, 8), 1 / 16)
        expected[[0, 1], [7, 2]] += 0.5
        np.testing.assert_array_equal(law, expected)
        np.testing.assert_array_equal(posterior, (expected - 1 / 16) / expected)
        no_switch = audit(np.ones_like(d), e, 0)
        np.testing.assert_array_equal(no_switch, (law, posterior))

    def test_final_gap_affects_posterior_only(self):
        d = np.array([[0.1, 0.7, 0.0], [0.1, 0.7, 2.0], [0.1, 0.7, 1000]])
        e = np.zeros_like(d)
        law, posterior = audit(d, e, 0.5)
        np.testing.assert_allclose(law, np.tile(law[0], (3, 1)), atol=1e-15)
        np.testing.assert_array_equal(posterior[0, ::2], 0)
        np.testing.assert_allclose(posterior[1] - 0.5, (posterior[0] - 0.5) * exp(-2))
        np.testing.assert_allclose(posterior[2], 0.5)

    def test_uninformative_records_and_large_batch_conservation(self):
        rng = np.random.default_rng(102)
        d = rng.random((4096, 3))
        e = np.full_like(d, 0.5)
        law, posterior = audit(d, e, 0.2)
        np.testing.assert_allclose(law, 1 / 8, atol=1e-15, rtol=0)
        np.testing.assert_allclose(posterior, 0.5, atol=1e-15, rtol=0)
        law, posterior = audit(d, rng.random(d.shape), 0.2)
        np.testing.assert_allclose(law.sum(axis=1), 1, atol=1e-14, rtol=0)
        np.testing.assert_allclose(
            (law * posterior).sum(axis=1), 0.5, atol=1e-14, rtol=0
        )

    def test_bad_inputs(self):
        x = np.ones((2, 3))
        for gap, error in [
            (x[0], x),
            (x, x[:1]),
            (x[:, :2], x[:, :2]),
            (-x, x),
            (x * np.inf, x),
            (x, -x),
            (x, x * 2),
            (x, x * np.nan),
        ]:
            with self.assertRaises(ValueError):
                audit(gap, error, 0.2)
        for coefficient in (np.nan, 1.01, -1, True, "0.2"):
            with self.assertRaises(ValueError):
                audit(x, x, coefficient)
