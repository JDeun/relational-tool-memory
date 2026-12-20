import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_cross_symmetry as s


class Cyclic(unittest.TestCase):
    def test_lift_invariant(self):
        rng = np.random.default_rng(6)
        for d in (1, 8):
            x = rng.normal(size=(3, 6 * d))
            b = rng.normal(size=2 * d)
            c = s.lift(b, d)
            folded = s.reduce_rows(x, d)
            np.testing.assert_allclose(folded @ b, x @ c, atol=1e-14)
            np.testing.assert_allclose(s.reduce_rows(c, d), b)
            rotated = np.roll(x.reshape(3, 2, 3, d), 1, axis=-2).reshape(3, -1)
            np.testing.assert_allclose(s.reduce_rows(rotated, d), folded)

    def test_original_penalty_survives_dimension_change(self):
        x = np.random.default_rng(212).normal(size=(8, 3))
        features = np.stack([np.roll(x, i, -1) for i in range(3)])[None]
        key = np.array([[i, 0, j] for i in range(4) for j in range(2)])
        _, coef = s.refit(key, features, 1)
        stats = [
            s.m.moments(features[:, :, 2 * i : 2 * i + 2], np.ones(2)) for i in range(4)
        ]
        for j in range(4):
            np.testing.assert_allclose(
                s.lift(coef[j], 1), s.m.solve(stats, j), atol=1e-12
            )
        with self.assertRaises(ValueError):
            s.reduce_rows(x, 8)
