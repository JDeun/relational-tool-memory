"""Causality, gradients, and the upper bound with unobserved future errors."""

import unittest
from itertools import product

import numpy as np
import rtm_trust_cause_stop as fit
import rtm_trust_cause_stop_limit as limit
import torch


class StopChecks(unittest.TestCase):
    def test_policy(self):
        m = (
            torch.linspace(-1, 1, 24, dtype=torch.float64)
            .reshape(3, 8)
            .requires_grad_()
        )
        weights = fit.chances(m)
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(m[:, 0]))
        for row, prob in zip(m, weights, strict=True):
            # Direct recursion over whether to stop or defer.
            future = 7.0
            for j in reversed(range(7)):
                p = (4 * row[j]).sigmoid()
                future = p * j + (1 - p) * future
            torch.testing.assert_close(
                future, prob @ torch.arange(8, dtype=torch.float64)
            )
        (weights @ torch.arange(8, dtype=torch.float64)).sum().backward()
        assert (m.grad[:, :-1] < 0).all() and (m.grad[:, -1] == 0).all()

    def test_empty_and_prior(self):
        raw = fit.early.read(True)
        v = fit.early.opportunities(raw)
        l = fit.early.thresholds(v)
        x, m = fit.features(raw, l)
        np.testing.assert_array_equal(fit.choose(m), fit.early.select(v, l)[..., 0])
        offset = torch.linspace(-1, 1, 2 * 128 * 8, dtype=x.dtype).reshape(2, 128, 8)
        paths = fit.expand(offset)
        for i in range(8):
            idx = i % 128
            torch.testing.assert_close(paths[idx, :, i], offset[fit.BITS[:, i], idx, i])
        np.testing.assert_array_equal(fit.choose(torch.full_like(m, -1)), 7)
        np.testing.assert_array_equal(fit.choose(torch.zeros_like(m)), 0)
        self.assertEqual(x.shape, (2, 128, 8, 16))

    def test_tree(self):
        rng = np.random.default_rng(1734)
        g = np.stack(
            [
                rng.normal(size=(10, 2**t)).repeat(2 ** (3 - t), axis=1)
                for t in (1, 2, 3)
            ],
            axis=-1,
        )
        p = rng.dirichlet(np.ones(8))
        v, _ = limit.solve(g, p)
        candidates = []
        for bits in product((0, 1), repeat=6):
            stop = np.array(bits[:2]).repeat(4)
            later = np.array(bits[2:]).repeat(2)
            candidates.append(
                np.where(stop, g[:, :, 0], np.where(later, g[:, :, 1], g[:, :, 2])) @ p
            )
        np.testing.assert_allclose(v, np.max(candidates, axis=0), rtol=0, atol=1e-14)
        g[0, 0, 0] += 1
        with self.assertRaises(AssertionError):
            limit.solve(g, p)
