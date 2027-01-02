import unittest

import numpy as np
import rtm_repair_memogainrange_policy as p


class Limits(unittest.TestCase):
    def test_leakage(self):
        x = np.array([[[1.0, 1.0, 0.0], [1.0, -1.0, 0.0]]])
        u = p.extrema(x, np.eye(3), np.ones(1), False)
        v = p.extrema(x, np.eye(3), np.ones(1), True)
        np.testing.assert_allclose(u[0, 0], [-3, 3])
        np.testing.assert_allclose(v[0, 0], [-2, 2])
        np.testing.assert_allclose(
            p.extrema(x, np.eye(3), -np.ones(1), True), -v[..., ::-1]
        )

    def test_ties(self):
        x = np.ones((2, 2, 3))
        x[:, 1] = 0
        np.testing.assert_allclose(
            p.extrema(x, np.eye(3), np.ones(2), False), 0, atol=1e-13
        )
        with self.assertRaises(ValueError):
            p.extrema(x, np.eye(3), np.zeros(2), False)

    def test_random(self):
        rng = np.random.default_rng(103)
        e = rng.standard_normal((50, 2, 3))
        k = rng.standard_normal((3, 3))
        limits = p.extrema(e, k, np.ones(50), False)
        a, b = (e * rng.uniform(0.5, 1.5, e.shape)).transpose(1, 0, 2)
        z = np.stack(
            [
                a.sum(-1) * b.sum(-1),
                0.25 * ((np.tanh(16 * a) @ k) * np.tanh(16 * b)).sum(-1),
            ],
            1,
        )
        self.assertTrue(((limits[..., 0] <= z) & (limits[..., 1] >= z)).all())
