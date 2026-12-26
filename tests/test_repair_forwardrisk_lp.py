"""Synthetic optimality certificates for the positive-RHS simplex solver."""

import unittest

import numpy as np
from rtm_repair_forwardrisk_lp import solve


class ForwardRiskLP(unittest.TestCase):
    def check_solution(self, c, A, b, want):
        c, A, b = map(np.asarray, (c, A, b))
        original = [z.copy() for z in (c, A, b)]
        x, y = solve(c, A, b)
        self.assertEqual(x.shape, c.shape)
        self.assertEqual(y.shape, b.shape)
        self.assertTrue(np.all(x >= 0))
        self.assertTrue(np.all(y >= 0))
        self.assertTrue(np.all(A @ x - b <= 1e-9))
        self.assertTrue(np.all(c - A.T @ y <= 1e-9))
        self.assertAlmostEqual(c @ x, want, delta=1e-9)
        self.assertAlmostEqual(b @ y, c @ x, delta=1e-9)
        for old, new in zip(original, (c, A, b), strict=True):
            np.testing.assert_array_equal(old, new)
        return x, y

    def test_known_solution_and_shadow_prices(self):
        x, y = self.check_solution([3, 2], [[1, 1], [1, 0], [0, 1]], [4, 2, 3], 10)
        np.testing.assert_allclose(x, [2, 2])
        np.testing.assert_allclose(y, [2, 1, 0])

    def test_negative_coefficients_and_zero_optimum(self):
        A = [[1, -1], [1, 0], [0, 1]]
        b = [0.25, 1, 1]
        x, y = self.check_solution([2, -1], A, b, 1.25)
        np.testing.assert_allclose(x, [1, 0.75])
        np.testing.assert_allclose(y, [1, 1, 0])
        x, y = self.check_solution([-5, 0], A, b, 0)
        np.testing.assert_array_equal(x, 0)
        np.testing.assert_array_equal(y, 0)

    def test_duplicate_constraints_and_tied_solutions(self):
        args = ([1, 1], [[1, 1], [1, 1], [1, 0], [0, 1]], [1, 1, 1, 1])
        x, y = self.check_solution(*args, 1)
        np.testing.assert_array_equal(x, [1, 0])
        np.testing.assert_array_equal(y, [1, 0, 0, 0])
        xx, yy = solve(*args)
        np.testing.assert_array_equal(xx, x)
        np.testing.assert_array_equal(yy, y)

    def test_planted_dense_optimum(self):
        # Twelve free coordinates, with all remaining variables at a bound.
        rng = np.random.default_rng(7378)
        n = 136
        target = np.r_[rng.uniform(0.2, 0.8, 12), np.ones(62), np.zeros(62)]
        active = rng.uniform(0.05, 1, (12, n))
        prices = rng.uniform(0.1, 0.8, 12)
        c = active.T @ prices + np.where(
            target == 1, 0.4, np.where(target == 0, -0.4, 0)
        )
        for m in (148, 300):
            with self.subTest(rows=m):
                loose = rng.uniform(-1, 1, (m - n - 12, n))
                A = np.vstack((active, loose, np.eye(n)))
                b = np.r_[active @ target, abs(loose).sum(1) + 1, np.ones(n)]
                self.check_solution(c, A, b, c @ target)

    def test_unbounded(self):
        for c, A, b in (([1], [[-1]], [2]), ([1, 0], [[1, -1]], [1])):
            with self.assertRaises(ValueError):
                solve(c, A, b)

    def test_invalid_inputs(self):
        for c, A, b in (
            ([], [[]], [1]),
            ([1], [], []),
            ([1, 1], [[1]], [1]),
            ([[2]], [[1]], [2]),
            ([1], [[1]], [[1]]),
            ([1], [[1]], [0]),
            ([1], [[1]], [-1]),
            ([np.nan], [[1]], [1]),
            ([1], [[np.inf]], [1]),
            ([1], [[1]], [np.nan]),
            ([1j], [[1]], [1]),
        ):
            with self.subTest(c=c, A=A, b=b), self.assertRaises(ValueError):
                solve(c, A, b)
