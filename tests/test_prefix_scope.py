"""Synthetic, enumerated checks of the scope of a shared code verification."""

import unittest
from itertools import product

import numpy as np
import rtm_prefix_scope as scope

RHO = np.arange(5) / 4
NEVER, LOCAL, HALF, ALL, BINARY, GRID, ORACLE = range(7)


def _distribution(bits, rho):
    # Draw either one shared assignment or four independent assignments.
    independent = np.prod(np.where(bits, 0.25, 0.75), axis=1)
    shared = np.zeros(16)
    for bit, weight in ((0, 0.75), (1, 0.25)):
        shared[(bits == bit).all(axis=1)] = weight
    return (1 - rho) * independent + rho * shared


def _histories(bits, worlds):
    # Sum all ordered six-observation records, without a binomial formula.
    mismatch = worlds[bits[:, 0] != bits[:, 1]].sum()
    count = np.zeros(7)
    for record in product((0, 1), repeat=6):
        count[sum(record)] += np.prod(np.where(record, mismatch, 1 - mismatch))
    return count


def _risk(target, pred, weights):
    brier = target * (1 - pred) ** 2 + (1 - target) * pred**2
    return np.average(brier.sum(axis=-1), axis=0, weights=weights)


def _requests():
    p = np.random.default_rng(5878).uniform(size=(12, 4))
    p[0] = 0.5
    p[1] = [0.5, 0.125, 0.875, 0.5]
    p[2] = [0.75, 0.25, 0.75, 0.25]
    p[3] = [0.5, 1, 0, 0]
    p[4] = [0.7, 0.3, 0.7, 0.3]
    # A single potentially informative request, just below and above the price.
    p[5:7] = 0.5
    p[5:7, 3] += np.sqrt((0.04 + np.array([-1e-8, 1e-8])) * 4 / 3)
    return p


class PrefixScope(unittest.TestCase):
    def test_worlds_and_history_likelihoods(self):
        g = scope.grid()
        bits = g["bits"]
        self.assertEqual(bits.shape, (16, 4))
        self.assertEqual(set(map(tuple, bits)), set(product((0, 1), repeat=4)))
        np.testing.assert_array_equal(g["rho"], RHO)
        worlds = np.stack([_distribution(bits, r) for r in RHO])
        mass = np.stack([_histories(bits, w) for w in worlds])
        for name, expected in (("worlds", worlds), ("mass", mass)):
            self.assertEqual(g[name].shape, expected.shape)
            np.testing.assert_allclose(g[name], expected, rtol=1e-13, atol=0)
            np.testing.assert_allclose(g[name].sum(axis=1), 1)
        np.testing.assert_allclose(g["worlds"] @ bits, 0.25)
        for i in range(4):
            for j in range(i):
                prob = g["worlds"][:, bits[:, i] != bits[:, j]].sum(axis=1)
                np.testing.assert_allclose(prob, 3 * (1 - RHO) / 8)

    def test_history_only_posterior_and_oracle(self):
        g = scope.grid()
        r = g["rates"]
        self.assertEqual(r.shape, (5, 7, 7))
        mass = np.stack(
            [_histories(g["bits"], _distribution(g["bits"], v)) for v in RHO]
        )
        for rule, value in ((LOCAL, 0), (HALF, 0.5), (ALL, 1)):
            np.testing.assert_array_equal(r[:, rule], value)
        for env, truth in enumerate(RHO):
            np.testing.assert_array_equal(r[env, ORACLE], truth)
            for rule, keep in ((BINARY, [0, 4]), (GRID, [0, 1, 2, 3, 4])):
                likelihood = mass[keep]
                posterior = likelihood / likelihood.sum(axis=0)
                np.testing.assert_allclose(r[env, rule], RHO[keep] @ posterior)
        np.testing.assert_array_equal(r[:, BINARY, 1:], 0)
        self.assertTrue((np.diff(r[:, GRID], axis=-1) < 0).all())

    def test_ties_price_and_unobserved_replies(self):
        g = scope.grid()
        p = _requests()
        result = scope.decide(p, g["rates"])
        picked = [max(range(4), key=lambda i: abs(row[i] - 0.5)) for row in p]
        np.testing.assert_array_equal(result["index"], picked)
        np.testing.assert_array_equal(result["index"][:4], [0, 1, 0, 1])
        buy = result["buy"]
        self.assertEqual(buy.shape, (5, 7, 7, 12))
        self.assertEqual(buy.dtype, np.bool_)
        self.assertEqual(result["gain"].shape, buy.shape)
        f = result["forecast"]
        self.assertEqual(f.shape, buy.shape + (2, 4))
        self.assertFalse(buy[:, NEVER].any())
        self.assertFalse(buy[..., 0].any())
        self.assertFalse(buy[:, LOCAL, :, 4].any())
        self.assertTrue(buy[:, ALL, :, 4].all())
        self.assertFalse(buy[..., 5].any())
        self.assertTrue(buy[:, 1:, :, 6].all())
        prior = 0.75 * p + 0.25 * (1 - p)
        untouched = np.broadcast_to(prior[:, None, :], f.shape)
        np.testing.assert_allclose(f[~buy], untouched[~buy])

    def test_conditional_forecasts_and_brier_reduction_by_world(self):
        g = scope.grid()
        bits = g["bits"]
        p = _requests()
        result = scope.decide(p, g["rates"])
        # Integrate over the semantic label independently of the four flips.
        # Every world gives a different vector of four Bernoulli target means.
        target = np.where(bits[:, None, :], 1 - p, p)
        for rule in range(LOCAL, ORACLE + 1):
            for r in np.unique(g["rates"][:, rule]):
                env, hist = np.where(g["rates"][:, rule] == r)
                weights = _distribution(bits, r)
                prior = np.average(target, axis=0, weights=weights)
                observed = bits[:, result["index"]]
                posterior = []
                for reply in (0, 1):
                    w = weights[:, None] * (observed == reply)
                    w /= w.sum(axis=0)
                    posterior.append((w[:, :, None] * target).sum(axis=0))
                post = np.stack(posterior, axis=1)
                updated = post[np.arange(12), observed.astype(int)]

                gain = _risk(target, prior, weights) - _risk(target, updated, weights)
                buy = gain > 0.04
                expected = np.where(buy[:, None, None], post, prior[:, None, :])
                for key, values in (
                    ("gain", gain),
                    ("buy", buy),
                    ("forecast", expected),
                ):
                    actual = result[key][env, rule, hist]
                    np.testing.assert_allclose(
                        actual, np.broadcast_to(values, actual.shape), atol=1e-14
                    )
