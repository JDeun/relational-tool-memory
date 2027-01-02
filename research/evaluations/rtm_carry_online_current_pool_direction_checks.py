"""Tests for direction-specific gains, common weights and negative certificates."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_direction as run


class Direction(unittest.TestCase):
    def test_grid(self):
        rng = np.random.default_rng(258401)
        grid = np.linspace(0, 1, 101)
        uv = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
        for _ in range(5):
            a = rng.normal(size=(4, 2))
            b = rng.random((4, 2))
            c = -rng.random(4)
            for tied in (True, False):
                d = run.bound(a, b, c, tied)
                x = np.column_stack([grid, grid]) if tied else uv
                best = (c + x @ a.T - (x * x) @ b.T).min(1).max()
                self.assertLessEqual(best, d["upper"] + 1e-12)
                w = np.broadcast_to(d["witness"], (2,))
                self.assertAlmostEqual(d["lower"], (c + a @ w - b @ (w * w)).min())

    def test_tying_hurts(self):
        a = np.tile([2.0, -2.0], (4, 1))
        b = np.ones_like(a)
        offset = np.full(4, -0.2)
        self.assertTrue(run.bound(a, b, offset, True)["excluded"])
        self.assertAlmostEqual(run.bound(a, b, offset, False)["lower"], 0.8)

    def test_conflict(self):
        a = np.array([[2.0, 0], [0, 2.0], [2.0, 0], [0, 2.0]])
        r = run.bound(a, np.ones_like(a), np.full(4, -0.6), False)
        self.assertGreater(min(r["single"]), 0)
        self.assertTrue(r["excluded"])
        self.assertAlmostEqual(r["upper"], -0.1)

    def test_direction_is_not_probability_sign(self):
        p = np.array([[[0.75, 0.5, 0.2]]])
        y = np.array([[[0, 1, 0]]])
        a, b = run.terms(
            p,
            y,
            np.array([[[-0.25, 0.0, 0.0]]]),
            np.array([[[0.0, 0.25, 0.0]]]),
            np.ones((1, 3), bool),
            np.ones(1),
        )
        np.testing.assert_allclose(a, [0.375 / 3, 0.25 / 3])
        np.testing.assert_allclose(b, [0.0625 / 3, 0.0625 / 3])
        np.testing.assert_array_equal(
            run.scales(np.array([-1.0, 0, 1]), np.zeros(3)), [0, 0, 1]
        )


if __name__ == "__main__":
    unittest.main()
