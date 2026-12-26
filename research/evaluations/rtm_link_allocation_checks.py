"""Verify scarce audit probabilities against exact joint enumeration."""

import itertools
import unittest

import numpy as np
import rtm_link_allocation as a


class BudgetTests(unittest.TestCase):
    def test_tied_lottery(self):
        rng = np.random.default_rng(1186)
        mass = np.array([0.5, 0.25, 0.125, 0.125])
        for _ in range(5):
            values = rng.integers(0, 3, (4, 4))
            weights = a.lottery(values, mass)
            expected = np.zeros((4, 4))
            for draw in itertools.product(range(4), repeat=4):
                k = np.array(draw)
                odds = mass[k]
                winners = a.swap.audit.ties(values[np.arange(4), k])
                expected[np.arange(4), k] += winners * odds.prod() / odds
            np.testing.assert_allclose(weights, expected, atol=1e-12, rtol=0)

    def test_null_and_unlimited(self):
        rng = np.random.default_rng(11861)
        groups = []
        prior = []
        for _ in range(4):
            u, v = rng.random((2, 16))
            l = rng.standard_normal(16)
            code = {"case": (rng.integers(0, 2, 16), 1 + rng.random((2, 12)))}
            obs = np.vstack([l, l[a.swap.INDEX]])
            groups.append(a.scores(obs, u, v, 0.5, code, True))
            before, _, ref, _ = a.trial.block(l, u, v, 0.5, code, True)
            prior.append((before, ref))
        out, _ = a.allocate(groups)
        for n, v in out.items():
            for j, (before, ref) in enumerate(prior):
                np.testing.assert_allclose(
                    v[0, :, j], (before["keep"] + ref) / 2, rtol=0, atol=1e-13
                )
                np.testing.assert_allclose(
                    v[1, :, j], (before[n] + ref) / 2, rtol=0, atol=1e-13
                )
                np.testing.assert_allclose(
                    v[2, :, j],
                    0.75 * v[0, :, j] + 0.25 * v[1, :, j],
                    rtol=0,
                    atol=1e-13,
                )
                assert np.all(v[:, 1, j] >= v[:, 0, j] ** 2 - 1e-12)
