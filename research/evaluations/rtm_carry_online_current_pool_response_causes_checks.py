"""Boundary optima, nested subspaces, stationarity and prefix invariants."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_causes as causes


class Causes(unittest.TestCase):
    def test_cases(self):
        x, loss, gap = causes.solve(np.eye(3), np.array([2, -0.5, 0.25]))
        np.testing.assert_allclose(x, [1, 0, 0.25])
        self.assertEqual(loss, -3.0625)
        self.assertLess(gap, 1e-12)
        x, loss, _ = causes.solve(np.ones((3, 3)), np.ones(3))
        self.assertAlmostEqual(x.sum(), 1.0)
        self.assertAlmostEqual(loss, -1.0)

    def test_nested(self):
        rng = np.random.default_rng(2919)
        grid = np.indices((11, 11, 11)).reshape(3, -1).T / 10
        for _ in range(25):
            a = rng.normal(size=(15, 3))
            b = rng.normal(size=15)
            w, loss, err = causes.learn(a.T @ a, a.T @ b)
            self.assertLess(err, 1e-8)
            self.assertTrue(np.all(np.diff(loss) <= 1e-11))
            self.assertAlmostEqual(w[2, 1], w[2, 2])
            np.testing.assert_allclose(
                w[1], np.clip((a.sum(1) @ b) / (a.sum(1) @ a.sum(1)), 0, 1)
            )
            self.assertLessEqual(
                np.sum((a @ w[-1] - b) ** 2),
                np.min(np.sum((grid @ a.T - b) ** 2, axis=1)) + 1e-12,
            )

    def test_prefix(self):
        x = np.zeros((1, 2, 3, 2, 8))
        x[0, 0, :, 1, 2:4] = np.eye(3, 2)
        steps = np.array([[2, 8, 12]])
        p = causes.causes(x, steps)
        self.assertEqual(p.shape, (1, 2, 64, 3))
        np.testing.assert_array_equal(
            p[0, 0, [0, 1, 2, 7, 8, 11, 12, 63]], np.eye(3)[[0, 0, 1, 1, 2, 2, 0, 0]]
        )
        np.testing.assert_array_equal(p[0, 1, :, 0], 1.0)


if __name__ == "__main__":
    unittest.main()
