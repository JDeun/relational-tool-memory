import unittest

import numpy as np
import rtm_carry_online_budget_paired_bilinear as trial


class TestBilinear(unittest.TestCase):
    def test_explicit_matrices_and_rotations(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(3, 11, 2, 8))
        w = rng.normal(size=(2, 8, 8))
        h = rng.normal(size=(4, 8, 8))
        z = trial.bilinear(x, w, h)
        self.assertEqual(z.shape, (3, 11, 2))
        for i, k in enumerate((3, 0)):
            expected = (x[..., 0, :] @ (w[0] @ h[k] @ w[1].T) * x[..., 1, :]).sum(-1)
            np.testing.assert_allclose(z[..., i], expected, atol=1e-10, rtol=0)

    def test_only_bilinear_column_can_change(self):
        prev = {"means": {"all": np.zeros((2, 8))}, "jack": np.zeros((2, 7))}
        v = np.zeros((2, 8))
        v[:, 2] = 1
        j = np.zeros((2, 7))
        j[:, 1] = 1
        result = {"means": {"all": v}, "jack": j}
        trial.compare(prev, result)
        j[:, 2] = 1
        with self.assertRaises(AssertionError):
            trial.compare(prev, result)
