"""Compare interval bounds with brute force and analytic optima."""

import unittest

import numpy as np
import rtm_age_rate_ceiling as task


class Ceiling(unittest.TestCase):
    def test_interior(self):
        y = np.array([1.0, 0.0, 0.0])
        for scale in (1.0, 0.001, 1000.0):
            params = tuple(np.full_like(y, c) for c in (1, scale, 0, 1))
            row = task.solve(params, y)
            self.assertLessEqual(row["lower"], 2 / 9 + 1e-12)
            self.assertLess(abs(row["observed"] - 2 / 9), 5e-9)

    def test_grid(self):
        rng = np.random.default_rng(1146)
        for _ in range(24):
            y = rng.integers(2, size=32)
            a, b = np.exp(rng.normal(0, 2, (2, len(y))))
            x, z = rng.uniform(size=(2, len(y)))
            params = a, b, x, z
            row = task.solve(params, y)
            grid = task.value(params, np.linspace(0, 1, 4097)[:, None])
            self.assertGreaterEqual(
                ((grid - y) ** 2).mean(1).min(), row["lower"] - 1e-12
            )
            self.assertLessEqual(row["gap"], 5e-9)

    def test_endpoints(self):
        rng = np.random.default_rng(45)
        x = rng.dirichlet(np.ones(8), size=(10, 2)).reshape(10, 2, 4, 2)
        x[:, 0, 1:] *= 0.5
        x[:, 0, 0] = (1 - x[:, 0, 1:].sum((1, 2)))[:, None] / 2
        rows = x.reshape(-1, 16) / 2
        s = rng.normal(0, 0.1, len(rows))
        args = task.endpoints(rows, s, 0.5)
        for t in (0.01, 0.2, 0.47):
            p = task.test.transport(rows, t / 0.5).reshape(10, 2, 4, 2)[:, 1]
            p[:, 1:] *= np.exp(16 * s[:, None, None])
            expected = p[:, :, 1].sum(1) / p.sum((1, 2))
            np.testing.assert_allclose(
                task.value(args, t), expected, rtol=0, atol=1e-12
            )
