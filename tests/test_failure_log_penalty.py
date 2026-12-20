"""Synthetic checks for adding an uninformative source and choosing its weight."""

import unittest
from itertools import product

import numpy as np
import rtm_failure_log_mixture as mixture
import rtm_failure_log_penalty as m


class TestFailureLogPenalty(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5833)
        self.prior = rng.dirichlet([1.1, 0.8, 2.0], size=(9, 8))
        self.z = rng.integers(2, size=(9, 8)).astype(bool)
        self.rates = rng.uniform(0.08, 0.92, size=(9, 3))
        self.weights = rng.dirichlet([0.5, 0.5, 1], size=9)
        self.prior[0] = [0.5, 0.25, 0.25]
        self.rates[0] = 0.75
        self.rates[1] = 0.5
        self.c = mixture.combine(self.prior, self.z, self.rates, self.weights)

    def _same(self, adjusted, expected):
        np.testing.assert_array_equal(adjusted["pay"], expected["pay"])
        for key in (
            "mixed",
            "yes",
            "no",
            "posterior",
            "skipRisk",
            "checkRisk",
            "evidence",
        ):
            with self.subTest(field=key):
                np.testing.assert_allclose(
                    adjusted[key], expected[key], rtol=0, atol=1e-12
                )

    def test_explicit_null_atom_and_posterior_mass(self):
        for value in (0.0, 0.125, 1.0, 4.0, 1e6):
            with self.subTest(lam=value):
                explicit = mixture.combine(
                    self.prior,
                    self.z,
                    np.column_stack((self.rates, np.full(len(self.z), 0.5))),
                    np.column_stack((self.weights, np.full(len(self.z), value)))
                    / (1 + value),
                )
                adjusted = m.adjust(self.prior, self.c, value)
                self._same(adjusted, explicit)
                evidence = self.c["evidence"]
                np.testing.assert_allclose(
                    adjusted["evidence"],
                    (evidence + value / 256) / (1 + value),
                    rtol=0,
                    atol=1e-14,
                )
                original = evidence / (evidence + value / 256)
                expected = original * self.c["posterior"] + (1 - original) * 0.5
                np.testing.assert_allclose(
                    adjusted["posterior"], expected, rtol=0, atol=1e-12
                )
        self.assertTrue(self.c["pay"][0])
        self.assertFalse(adjusted["pay"][0])

    def test_all_log_patterns_have_unit_mass(self):
        z = np.array(list(product((False, True), repeat=8)))
        prior = np.repeat(self.prior[2:3], len(z), axis=0)
        rates = np.repeat(self.rates[2:3], len(z), axis=0)
        weights = np.repeat(self.weights[2:3], len(z), axis=0)
        c = mixture.combine(prior, z, rates, weights)
        out = m.adjust(prior, c, 0.37)
        mass = out["evidence"]
        self.assertAlmostEqual(float(mass.sum()), 1.0, delta=1e-12)
        self.assertAlmostEqual(float(mass @ out["posterior"]), 0.5, delta=1e-12)
        np.testing.assert_allclose(
            np.einsum("b,bic->ic", mass, out["mixed"]), prior[0], rtol=0, atol=1e-12
        )

    def test_identity_null_and_order_reversal(self):
        self._same(m.adjust(self.prior, self.c, 0.0), self.c)
        adjusted = m.adjust(self.prior, self.c, 0.75)
        for key in ("yes", "no", "mixed"):
            np.testing.assert_allclose(
                adjusted[key][1], self.prior[1], rtol=0, atol=1e-12
            )
        self.assertFalse(adjusted["pay"][1])
        reversed_order = mixture.combine(self.prior, ~self.z, self.rates, self.weights)
        expected = {
            **adjusted,
            "yes": adjusted["no"],
            "no": adjusted["yes"],
            "posterior": 1 - adjusted["posterior"],
        }
        self._same(m.adjust(self.prior, reversed_order, 0.75), expected)

    def test_invalid_penalties(self):
        for bad in (-1.0, -1e-10, np.inf, -np.inf, np.nan):
            with self.subTest(lam=bad), self.assertRaises(ValueError):
                m.adjust(self.prior, self.c, bad)

    def test_first_eligible_weight_uses_paired_sample_error(self):
        costs = np.array([[0.00025, 0.00055], [0.0008, 0.0008], [-0.001, -0.001]])
        # First row has mean 0.0004 and sample SE 0.00015. Population SD would pass.
        upper = costs.mean(1) + 3 * costs.std(1, ddof=1) / np.sqrt(2)
        self.assertAlmostEqual(upper[0], 0.00085, delta=1e-15)
        self.assertEqual(upper[1], 0.0008)
        self.assertEqual(m.choose(costs), 1)
        self.assertEqual(m.choose(costs[:, ::-1]), 1)
        self.assertEqual(m.choose(costs[1:]), 0)
        with self.assertRaises(ValueError):
            m.choose(costs[:1])

    def test_error_scales_with_number_of_batches(self):
        # Repeating the same spread with more batches decreases the standard error.
        small = np.array([[0.0002, 0.0006], [0.0, 0.0]])
        self.assertEqual(m.choose(small), 1)
        self.assertEqual(m.choose(np.tile(small, (1, 8))), 0)
        with self.assertRaises(ValueError):
            m.choose(np.full((3, 4), 0.00081))
