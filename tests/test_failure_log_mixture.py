"""R5827. Synthetic checks of shared-order inference with uncertain reliability."""

import unittest
from math import prod

import numpy as np
import rtm_failure_log_mixture as m
import rtm_failure_log_transfer as transfer
from test_failure_log_selective import TARGETS, _individual_risk


def _moment(flags, hits, misses):
    """Exact Beta integrals for a particular ordered sequence, without quadrature."""
    value = (0.5 ** (hits + misses)) / 3
    for width in (1, 4, 8):
        a = int(flags[-width:].sum()) + 1
        b = width + 2 - a
        numerator = prod(range(a, a + hits)) * prod(range(b, b + misses))
        denominator = prod(range(a + b, a + b + hits + misses))
        value += 2 / 9 * numerator / denominator
    return value


def _enumerate(prior, z, likelihood):
    # Integrate one batch-wide rate over the complete eight-bit likelihood.
    # Each of the 3**8 assignments contributes once under each orientation.
    worlds = np.array(list(np.ndindex(*(3,) * 8)))
    mass = prior[np.arange(8), worlds].prod(axis=1)
    hits = (TARGETS[worlds, 0] == z).sum(axis=1)
    joint = np.empty((2, 8, 3))
    for j, matches in enumerate((hits, 8 - hits)):
        weights = mass * likelihood[matches]
        for i, column in enumerate(worlds.T):
            joint[j, i] = np.bincount(column, weights=weights, minlength=3)
    evidence = joint[:, 0].sum(1)
    orient = evidence / evidence.sum()
    yes, no = joint / evidence[:, None, None]
    mixed = joint.sum(axis=0) / evidence.sum()

    def loss(states):
        return np.mean([_individual_risk(p) for p in states])

    skip = loss(mixed)
    check = 0.04 / 8 + orient[0] * loss(yes) + orient[1] * loss(no)
    return {
        "pay": check < skip,
        "skipRisk": skip,
        "checkRisk": check,
        "posterior": orient[0],
        "yes": yes,
        "no": no,
        "mixed": mixed,
    }


class TestFailureLogMixture(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(872)
        self.prior = rng.dirichlet([1.0, 0.8, 1.5], size=(5, 8))
        self.z = rng.integers(2, size=(5, 8)).astype(bool)
        self.flags = rng.integers(2, size=(5, 8)).astype(bool)
        self.rates = rng.uniform(0.04, 0.96, (5, 3))
        self.weights = rng.dirichlet([1, 2, 3], size=5)

    def _compare(self, result, expected):
        for key in ("pay", "posterior", "yes", "no", "mixed", "skipRisk", "checkRisk"):
            with self.subTest(field=key):
                if key == "pay":
                    np.testing.assert_array_equal(result[key], expected[key])
                else:
                    np.testing.assert_allclose(
                        result[key], expected[key], rtol=0, atol=1e-12
                    )

    def test_quadrature_mass_and_predictive_moments_for_all_histories(self):
        flags = np.array(list(np.ndindex(*(2,) * 8)), dtype=bool)
        rates, weights = m.quadrature(flags)
        self.assertEqual(rates.shape, weights.shape)
        self.assertEqual(rates.shape[0], len(flags))
        self.assertTrue(((rates > 0) & (rates < 1)).all())
        self.assertTrue((weights >= 0).all())
        np.testing.assert_allclose(weights.sum(1), 1, rtol=0, atol=1e-12)
        for k in (1, 2, 8):
            exact = [_moment(row, k, 0) for row in flags]
            np.testing.assert_allclose(
                (weights * rates**k).sum(1), exact, rtol=0, atol=1e-12
            )

    def test_degree_nine_and_dense_rule_against_exact_beta_integral(self):
        short = m.combine(self.prior, self.z, *m.quadrature(self.flags, degree=9))
        dense = m.combine(self.prior, self.z, *m.quadrature(self.flags, degree=21))
        self._compare(short, dense)
        for i in (0, 2):
            likelihood = np.array([_moment(self.flags[i], k, 8 - k) for k in range(9)])
            expected = _enumerate(self.prior[i], self.z[i], likelihood)
            self._compare({key: short[key][i] for key in expected}, expected)

    def test_unequal_hypotheses_are_updated_before_order_is_revealed(self):
        result = m.combine(self.prior, self.z, self.rates, self.weights)
        for i in (1, 3):
            r = self.rates[i]
            likelihood = np.array(
                [self.weights[i] @ (r**k * (1 - r) ** (8 - k)) for k in range(9)]
            )
            expected = _enumerate(self.prior[i], self.z[i], likelihood)
            self._compare({key: result[key][i] for key in expected}, expected)

    def test_identical_rates_collapse_to_single_policy(self):
        r = np.array([0.12, 0.5, 0.75, 0.95, 0.6])
        expected = transfer.policy(self.prior, self.z, r)
        self._compare(
            m.combine(self.prior, self.z, r[:, None], np.ones((5, 1))), expected
        )
        repeated = np.repeat(r[:, None], 3, axis=1)
        self._compare(m.combine(self.prior, self.z, repeated, self.weights), expected)

    def test_reversing_all_rate_signs_only_swaps_the_branches(self):
        original = m.combine(self.prior, self.z, self.rates, self.weights)
        reversed_rates = m.combine(self.prior, self.z, 1 - self.rates, self.weights)
        expected = {
            **original,
            "posterior": 1 - original["posterior"],
            "yes": original["no"],
            "no": original["yes"],
        }
        self.assertFalse(np.allclose(original["yes"], original["no"]))
        self._compare(reversed_rates, expected)
        self._compare(
            m.combine(self.prior, ~self.z, self.rates, self.weights), expected
        )
