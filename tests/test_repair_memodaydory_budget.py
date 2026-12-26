"""Synthetic analytic solutions for row-constrained squared-hinge regression."""

import unittest

import numpy as np
from rtm_repair_memodaydory_budgetcert import certificate
from rtm_repair_memodaydory_budgetfit import solve


def orthogonal():
    x = np.eye(5)
    a = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.5, 0.5, -0.5, 0.5],
            [0.0, 0.0, 0.0, -1.0],
        ]
    )
    target = np.array([4.0, 1.0, -3.0, 2.0, 0.0])
    radius = np.array([0.25, 2.0, 0.1, 0.5, 1.0])
    return x, a, target, radius


class BudgetFit(unittest.TestCase):
    def fitted(self, x, a, target, radius):
        coef, normal, niter = solve(x @ x.T, a, target, radius)
        self.assertGreater(niter, 0)
        self.assertEqual(coef.shape, a.shape)
        self.assertEqual(normal.shape, a.shape)
        self.assertTrue(np.isfinite(coef).all() and np.isfinite(normal).all())
        proof = certificate(x, a, target, radius, coef, normal)
        self.assertGreaterEqual(proof["gap"], 0.0)
        self.assertLessEqual(proof["relative"], 1e-8)
        self.assertAlmostEqual(
            proof["objective"] - proof["lower"], proof["gap"], places=10
        )
        w = x.T @ coef
        moves = x @ w
        self.assertTrue((np.linalg.norm(moves, axis=1) <= radius + 1e-10).all())
        residual = np.maximum(target - (a * moves).sum(axis=1), 0)
        primal = 0.05 * np.square(w).sum() + 0.5 * residual @ residual
        self.assertAlmostEqual(proof["objective"], primal, places=10)
        return w, normal

    def test_identity_radial_solution(self):
        x, a, t, r = orthogonal()
        w, normal = self.fitted(x, a, t, r)
        # The minimizer for each unit direction has scalar coordinate
        # max(t,0)/(1+lambda) until it reaches the ball boundary.
        length = np.minimum(np.maximum(t, 0) / 1.1, r)
        expected = length[:, None] * a
        np.testing.assert_allclose(w, expected, rtol=1e-6, atol=1e-6)
        dual = a * np.maximum(t - 1.1 * length, 0)[:, None]
        np.testing.assert_allclose(normal, dual, rtol=1e-6, atol=1e-6)

    def test_shared_feature_tightest_row_constrains_all(self):
        x = np.ones((3, 1))
        a = np.array([[1.0], [1.0], [-1.0]])
        t = np.array([4.0, 1.0, 1.0])
        r = np.array([2.0, 0.4, 3.0])
        # The free solution exceeds 1. The single shared prediction must
        # respect row 1 even though rows 0 and 2 allow larger changes.
        w, normal = self.fitted(x, a, t, r)
        np.testing.assert_allclose(w, [[0.4]], atol=1e-6, rtol=0)
        np.testing.assert_allclose(
            normal[:, 0], [0.0, 4.0 - 3.1 * 0.4, 0.0], atol=1e-6, rtol=0
        )

    def test_loose_radius_matches_primal_ridge(self):
        rng = np.random.default_rng(1814)
        x = rng.normal(size=(8, 5))
        for k in (1, 4):
            a = rng.normal(size=(len(x), k))
            a /= np.linalg.norm(a, axis=1, keepdims=True)
            design = (x[:, :, None] * a[:, None, :]).reshape(len(x), -1)
            # Prescribe strictly positive residuals to keep every hinge active.
            residual = rng.uniform(0.01, 0.1, len(x))
            t = residual + 10 * design @ (design.T @ residual)
            reference = np.linalg.solve(
                design.T @ design + 0.1 * np.eye(design.shape[1]), design.T @ t
            )
            np.testing.assert_allclose(
                t - design @ reference, residual, atol=1e-12, rtol=0
            )
            w, normal = self.fitted(x, a, t, np.full(len(x), 100.0))
            np.testing.assert_allclose(w.ravel(), reference, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(normal, 0, atol=1e-6, rtol=0)

    def test_nonpositive_residual_requires_no_write(self):
        x, a, target, radius = orthogonal()
        w, normal = self.fitted(x, a, -np.abs(target), radius)
        np.testing.assert_allclose(w, 0, atol=1e-7, rtol=0)
        np.testing.assert_allclose(normal, 0, atol=1e-7, rtol=0)

    def test_malformed_systems(self):
        x, a, t, r = orthogonal()
        for args in (
            (x[:, :-1], a, t, r),
            (x + np.eye(5, k=1), a, t, r),
            (-x, a, t, r),
            (x, a[:-1], t, r),
            (x, a, t[:, None], r),
            (x, a, t, r[:-1]),
            (x, a, t, np.zeros_like(r)),
            (x, a, t, -r),
            (x, np.full_like(a, np.nan), t, r),
            (x, a, np.full_like(t, np.inf), r),
            (x, a, t, np.full_like(r, np.nan)),
        ):
            with self.assertRaises(ValueError):
                solve(*args)

    def test_certificate_detects_tampering(self):
        x, a, t, r = orthogonal()
        coef, normal, _ = solve(x @ x.T, a, t, r)
        certificate(x, a, t, r, coef, normal)
        for wrong_w, wrong_normal in (
            (np.zeros_like(coef), normal),
            (2 * coef, normal),
            (coef, np.zeros_like(normal)),
            (coef, -normal),
            (coef, np.roll(normal, 1, axis=1)),
        ):
            with self.assertRaises((ValueError, AssertionError, ArithmeticError)):
                certificate(x, a, t, r, wrong_w, wrong_normal)
