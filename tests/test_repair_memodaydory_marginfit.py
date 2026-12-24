"""Synthetic orthant solves and squared-hinge fits for scalar and tangent maps."""

import unittest
from itertools import combinations

import numpy as np
from rtm_repair_memodaydory_margincheck import check
from rtm_repair_memodaydory_marginfit import fit, positive_solve


def exhaustive(h, target):
    """Minimize on every face, retaining the best feasible stationary point."""
    n = len(target)
    best = np.zeros(n)
    value = 0.0
    for size in range(1, n + 1):
        for face in combinations(range(n), size):
            candidate = np.zeros(n)
            candidate[list(face)] = np.linalg.solve(
                h[np.ix_(face, face)], target[list(face)]
            )
            if candidate.min() < 0:
                continue
            objective = candidate @ h @ candidate / 2 - target @ candidate
            if objective < value:
                best, value = candidate, objective
    return best


class PositiveSolve(unittest.TestCase):
    def test_against_every_support(self):
        rng = np.random.default_rng(2714)
        for n in (1, 3, 5, 8):
            for shared in (False, True):
                for trial in range(3):
                    with self.subTest(n=n, shared=shared, trial=trial):
                        x = rng.normal(size=(n, n + 2))
                        if shared:
                            x = rng.normal(size=(1, n + 2)) + x * 0.01
                        h = x @ x.T + 0.05 * np.eye(n)
                        target = rng.normal(size=n)
                        result = positive_solve(h, target)
                        np.testing.assert_allclose(
                            result, exhaustive(h, target), rtol=1e-10, atol=1e-10
                        )
                        gradient = h @ result - target
                        self.assertGreaterEqual(result.min(), 0)
                        self.assertGreaterEqual(gradient.min(), -1e-10)
                        np.testing.assert_allclose(result * gradient, 0, atol=1e-10)

    def test_boundary_changes_and_empty_support(self):
        h = np.array([[10.0, 2.0], [2.0, 1.0]])
        # Coordinate zero enters first, then must leave the active set.
        np.testing.assert_allclose(positive_solve(h, np.array([1.5, 1.0])), [0.0, 1.0])
        np.testing.assert_allclose(
            positive_solve(h, h @ np.array([2.0, 3.0])), [2.0, 3.0]
        )
        for target in (np.zeros(2), np.array([-1.0, 0.0]), -np.ones(2)):
            np.testing.assert_array_equal(positive_solve(h, target), np.zeros(2))

    def test_invalid_systems(self):
        for h, t in (
            (np.zeros((0, 0)), np.zeros(0)),
            (np.eye(3), np.ones(2)),
            (np.eye(2), np.ones((2, 1))),
            (np.eye(2), np.array([1.0, np.inf])),
            (np.full((2, 2), np.nan), np.ones(2)),
        ):
            with self.assertRaises(ValueError):
                positive_solve(h, t)
        with self.assertRaises(np.linalg.LinAlgError):
            positive_solve(np.diag([1.0, -1.0]), np.ones(2))
        with self.assertRaises(AssertionError):
            positive_solve(np.array([[2.0, 0.0], [1.0, 2.0]]), np.ones(2))


class MarginFit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(794)
        self.jac = rng.normal(size=(8, 6))
        self.x = rng.normal(size=(8, 5))
        self.y = np.array([0, 1, 1, 0, 1, 0, 1, 0], np.float32)
        self.sign = 2 * self.y - 1

    def fitted(self, x, base, jac, loss):
        w, v = fit(x, base, self.y, jac, loss)
        audit = check(x, base, self.y, jac, w, v, loss)
        self.assertTrue(audit["verified"])
        self.assertLessEqual(audit["kkt"], audit["kktBound"])
        g = 1.0 if jac is None else jac @ v.T
        scores = base + ((x @ w) * g).sum(1)
        return scores, w, v

    def test_no_penalty_for_already_confident_predictions(self):
        base = self.sign * np.arange(3, 11)
        for jac in (None, self.jac):
            scores, w, _ = self.fitted(self.x, base, jac, "margin")
            np.testing.assert_array_equal(w, 0)
            np.testing.assert_array_equal(scores, base)
            _, ridge, _ = self.fitted(self.x, base, jac, "ridge")
            self.assertGreater(np.linalg.norm(ridge), 0)

    def test_strictly_active_margin_reduces_to_ridge(self):
        # Orthogonal features isolate the rows while keeping nonzero regularization.
        x = np.eye(8)
        base = -self.sign
        for jac in (None, self.jac):
            fitted = self.fitted(x, base, jac, "margin")
            self.assertTrue((self.sign * fitted[0] < 2).all())
            ridge = self.fitted(x, base, jac, "ridge")
            for left, right in zip(fitted, ridge, strict=True):
                np.testing.assert_allclose(left, right, rtol=1e-6, atol=1e-7)

    def test_mixed_margins_and_corruption(self):
        base = self.sign * np.array([20, -2, 21, 0, 22, 1, 23, -1])
        for jac in (None, self.jac):
            scores, w, v = self.fitted(self.x, base, jac, "margin")
            self.assertTrue((self.sign[::2] * scores[::2] > 2).all())
            self.assertTrue((self.sign[1::2] * scores[1::2] < 2).any())
            stronger = base.copy()
            stronger[::2] *= 2
            _, same, _ = self.fitted(self.x, stronger, jac, "margin")
            np.testing.assert_array_equal(same, w)
            corrupted = w.copy()
            corrupted[0, 0] += 0.2
            with self.assertRaises(ValueError):
                check(self.x, base, self.y, jac, corrupted, v, "margin")

    def test_malformed_training_data(self):
        x, b, y, g = self.x, self.sign, self.y, self.jac
        for args in (
            (x, b, y, g, "other"),
            (x.ravel(), b, y, g, "margin"),
            (x[:, :0], b, y, g, "margin"),
            (x[:0], b[:0], y[:0], None, "ridge"),
            (x, b[:-1], y, g, "ridge"),
            (x, b, y[:, None], g, "margin"),
            (x, b, y + 1, g, "margin"),
            (x, np.full(8, np.nan), y, g, "margin"),
            (np.full_like(x, np.inf), b, y, g, "ridge"),
            (x, b, y, g[:-1], "margin"),
            (x, b, y, g[:, :3], "margin"),
            (x, b, y, np.zeros_like(g), "margin"),
            (x, b, y, np.full_like(g, np.nan), "ridge"),
        ):
            with self.assertRaises(ValueError):
                fit(*args)
