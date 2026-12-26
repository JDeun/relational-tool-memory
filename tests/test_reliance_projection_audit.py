"""Synthetic feasibility and optimality checks with no trial inputs."""

import unittest

import numpy as np
from rtm_reliance_projection_audit import check


def fixture(u, p, cond, x):
    prior = np.broadcast_to(np.array(u, float), (24, 4, 3)).copy()
    first = np.full((24, 4), p, dtype=float)
    old = np.broadcast_to(np.array(cond, float), (24, 4, 2, 3)).copy()
    slope = np.array(x, float)
    new = np.stack((prior + (1 - p) * slope, prior - p * slope), axis=-2)
    return prior, first, old, new


class ProjectionAuditTest(unittest.TestCase):
    def test_interior_and_nonoptimal_feasible(self):
        u, p, c, v = fixture(
            [0.5, 0.5, 0.5], 0.5, [[0.5, 0.3, 0.2], [0.5, 0.7, 0.8]], [0, -0.4, -0.6]
        )
        self.assertLess(check(u, p, c, v), 1e-14)
        # Preserve all constraints while creating an improving pairwise move.
        v[23, 3] += np.array([[0.02, -0.02, 0], [-0.02, 0.02, 0]])
        self.assertAlmostEqual(check(u, p, c, v), 0.04)

    def test_one_active_bound(self):
        # Unconstrained slope [.3,-.8,-.5] violates the second lower
        # bound by .4. Each remaining coordinate must absorb half.
        u, p, c, v = fixture(
            [0.9, 0.2, 0.4], 0.5, [[0.3, 0.2, 0.5], [0, 1, 1]], [0.1, -0.4, -0.7]
        )
        for idx in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
            self.assertLess(check(u[..., idx], p, c[..., idx], v[..., idx]), 1e-14)
        self.assertGreater(check(u, p, c, c), 0.1)

    def test_vertex_and_degenerate_box(self):
        a = fixture(
            [0.9, 0.2, 0.4], 0.5, [[0.8, 0.1, 0.1], [0, 1, 1]], [0.2, -0.4, -0.8]
        )
        self.assertLess(check(*a), 1e-14)
        # A known first and last target fix two slopes at zero.
        b = fixture([1, 0.75, 0], 0.25, [[0.3, 0.2, 0.5], [0, 1, 1]], [0, -1, 0])
        self.assertLess(check(*b), 1e-14)

    def test_asymmetry_and_invalid_conditional(self):
        rng = np.random.default_rng(5955)
        p = rng.uniform(0.03, 0.97, size=(24, 4))
        a, b = rng.dirichlet(np.ones(3), size=(2, 24, 4))
        v = np.stack([a, 1 - b], axis=-2)
        u = p[..., None] * a + (1 - p[..., None]) * (1 - b)
        self.assertLess(check(u, p, v, v), 1e-14)
        bad = v.copy()
        bad[0, 1, 0, 2] = 1.3
        self.assertGreaterEqual(check(u, p, v, bad), 0.3)
        with self.assertRaises(ValueError):
            check(u[0], p, v, v)
        for q in (0, 1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                check(u, np.full_like(p, q), v, v)
        v[-1, 1, 1, 0] = np.nan
        with self.assertRaises(ValueError):
            check(u, p, v, bad)
