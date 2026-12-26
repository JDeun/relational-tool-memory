import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_directional as m


class DirectionTest(unittest.TestCase):
    def test_hull(self):
        c = np.array([0.1, 0.9, 0.5, 0.1])
        a = np.array([0.4, 0.7, 0.5, 0.3])
        u = np.array([0.3, 0.4, 0.2, 0.8])
        v = np.array([0.7, 0.6, 0.7, 0.95])
        ctx = m.Correction(c, a, u, v)
        np.testing.assert_allclose(ctx.m, [0.3, 0.6, 0.5, 0.8])
        np.testing.assert_allclose(ctx.other, [0.5, 0.3, 0.5, 1])
        for t, x in [(0.0, a), (-20.0, c), (20.0, ctx.other)]:
            np.testing.assert_allclose(ctx.apply(np.full(4, t)), x)
        with self.assertRaises(ValueError):
            ctx.apply(np.array([0, 0, 0, np.nan]))

    def test_optimum(self):
        rng = np.random.default_rng(5522)
        c, u, v = rng.random((3, 3, 65))
        ctx = m.Correction(c, c, u, v)
        for x in np.linspace(0, 1, 201):
            gains = np.minimum((u - c) ** 2 - (u - x) ** 2, (v - c) ** 2 - (v - x) ** 2)
            self.assertTrue((gains <= ctx.h**2 + 1e-13).all())
        rival = m.Correction(c, ctx.m, v, u)
        np.testing.assert_array_equal(ctx.h, rival.h)
        for t in (-4.0, -0.5, 0.0, 1.0, 3.0):
            pred = rival.apply(np.full_like(c, t))
            for target in (u, v, (u + v) / 2):
                self.assertTrue(
                    ((target - pred) ** 2 <= (target - c) ** 2 + 1e-13).all()
                )

    def test_bad_anchor(self):
        with self.assertRaises(ValueError):
            m.Correction(
                np.array([0.4]), np.array([0.2]), np.array([0.6]), np.array([0.8])
            )

    def test_movement(self):
        c = np.array([0.1, 0.9, 0.5, 0.1])
        a = np.array([0.4, 0.7, 0.5, 0.3])
        ctx = m.Correction(
            c, a, np.array([0.3, 0.4, 0.2, 0.8]), np.array([0.7, 0.6, 0.7, 0.95])
        )
        x = ctx.apply(np.array([1.0, -1.0, 1.0, 0.0]))
        np.testing.assert_array_equal(m.movements(np.ones(4), ctx, x), [4, 3, 1, 1, 2])
