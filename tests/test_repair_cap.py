import unittest

import numpy as np
import rtm_repair_cap_verify as v


class Cap(unittest.TestCase):
    def test_mass(self):
        x = np.eye(129)
        y = v.grid.bounded(x, 12)
        np.testing.assert_allclose(y.sum(1), 1)
        np.testing.assert_allclose(y @ np.arange(129), np.clip(np.arange(129), 12, 116))
        with self.assertRaises(ValueError):
            v.grid.bounded(x, 64)

    def test_timing(self):
        p = np.array([[-1, 1, 1], [1, 0, 2]])
        w = v.challenge.shift(p, 8, 32)
        self.assertTrue(w[0].all())
        np.testing.assert_array_equal(
            w[1, :, 1], np.isin(np.arange(64), np.arange(8, 32))
        )
        self.assertEqual(w[1].sum(), 24)

    def test_summary(self):
        z = np.zeros((32, 64, 3, 2))
        for j in range(3):
            z[8 * (j + 1) : 8 * (j + 2), 8:32, j] = 1
            z[8 * (j + 1) : 8 * (j + 2), 32:40, j] = 2
        x = v.detail.segment(z, 8, 32)
        np.testing.assert_allclose(x[:, 0], [1.0, 2.0, 0.5, 1.0, 2.0])

    def test_barrier(self):
        k = v.independent.transition(
            np.array([0.95]), np.array([[[0.45, 0.05], [0.45, 0.05]]]), 0.0, 0.0
        )
        np.testing.assert_allclose(k[:, :, 0, 0], 1)
        np.testing.assert_allclose(k[:, :, -1, -1], 1)
        y = v.grid.bounded(k, 4)
        np.testing.assert_equal(y[..., 0], 0)
        np.testing.assert_equal(y[..., -1], 0)
