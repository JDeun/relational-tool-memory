"""Validate closed interval optimization and probability constraints."""

import unittest

import numpy as np
import rtm_trust_cause_reply_bound as limit


class ReplyLimits(unittest.TestCase):
    def test_vertex_and_boundary(self):
        a = np.array([-1.0, 0.0, 1.0, -1.0, -2.0])
        b = np.array([1.0, -0.2, -0.4, 3.0, -1.0])
        np.testing.assert_allclose(
            limit.maximum(a, b), [0.25, 0.0, 0.6, 2.0, 0.0], atol=1e-14, rtol=0
        )

    def test_grid_agrees_with_paired_formula(self):
        gen = np.random.default_rng(1701)
        off, p, q = gen.random((3, 64))
        y = gen.integers(2, size=64)
        weights = np.linspace(0.0, 1.0, 4097)[:, None]

        def loss(v):
            return (off + weights * (v - off) - y) ** 2

        exact = limit.paired(y, off, p, q)
        grid = (loss(q) - loss(p)).max(0)
        assert (grid <= exact + 1e-14).all()
        np.testing.assert_allclose(exact, grid, atol=2e-8, rtol=0)

    def test_no_impact_when_conditional_outcomes_agree(self):
        z = np.eye(4)[:, :, None] * np.array([0.25, 0.75])
        np.testing.assert_allclose(limit.endpoints(z), 0.75, atol=1e-12, rtol=0)
