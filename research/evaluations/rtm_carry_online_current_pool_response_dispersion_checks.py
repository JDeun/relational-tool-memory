"""Dispersion checks with independent path pairs and single-path limits."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_dispersion as study


class Dispersion(unittest.TestCase):
    def test_pairs(self):
        rng = np.random.default_rng(2968)
        p = rng.random((3, 2, 4, 5, 6))
        w = np.array([0.5, 0.2, 0.2, 0.1])
        y = rng.integers(0, 2, (3, 6))
        parts, _ = study.split(p, y, w)
        var = sum(
            w[i] * w[j] * (p[:, :, i] - p[:, :, j]) ** 2
            for i in range(4)
            for j in range(i)
        )
        np.testing.assert_allclose(parts[..., 2], var, rtol=0, atol=1e-15)
        other, _ = study.split(p, 1 - y, w)
        np.testing.assert_array_equal(other[..., 2], parts[..., 2])

    def test_one_path(self):
        p = np.array([0.1, 0.9]).reshape(1, 1, 2, 1, 1)
        y = np.ones((1, 1))
        parts, _ = study.split(p, y, np.array([0.0, 1.0]))
        np.testing.assert_allclose(parts.ravel(), [0.01, 0.01, 0.0])
        parts, _ = study.split(p, y, np.array([0.5, 0.5]))
        np.testing.assert_allclose(parts.ravel(), [0.41, 0.25, 0.16])
        with self.assertRaises(AssertionError):
            study.split(p, y, np.array([0.4, 0.4]))


if __name__ == "__main__":
    unittest.main()
