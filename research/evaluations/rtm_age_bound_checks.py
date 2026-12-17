"""R1142–43. Zero support, log-odds bounds, and orientation checks."""

import unittest

import numpy as np
import rtm_age_bound as test


class Bounds(unittest.TestCase):
    def test_change(self):
        x = np.zeros((5, 2, 4, 2))
        q = np.array([[0.5, 0.1], [0.9, 0.5], [0.4, 0.4], [0.0, 0.3], [0.2, 1.0]])
        x[:, :, 0, 0] = 1 - q
        x[:, :, 1, 1] = q
        x /= 2
        z = test.log_change(x)
        np.testing.assert_allclose(
            z, [-np.log(9), -np.log(9), 0.0, 0.0, 0.0], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(test.log_change(x[:, ::-1]), -z, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(test.log_change(x[:, :, :, ::-1]), z)

    def test_boundaries(self):
        z = np.array([-1, -1, 0, 1, 1], float)
        s = np.array([-1, 1, 0.1, -1, 1], float)
        out = test.limit(z, s)
        np.testing.assert_array_equal(z + 16 * out["bounded"], [-2, 0, 0, 0, 2])
        np.testing.assert_array_equal(z + 16 * out["boost"], [-2, -1, 0, 1, 2])
        np.testing.assert_array_equal(z + 16 * out["shrink"], [-1, 0, 0, 0, 1])

    def test_arbitrary(self):
        rng = np.random.default_rng(1142)
        z = rng.normal(0, 5, 1000)
        s = rng.uniform(-1, 1, 1000)
        for k, v in test.limit(z, s).items():
            np.testing.assert_allclose(test.limit(-z, -s)[k], -v, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(test.limit(z, np.zeros_like(s))[k], 0.0)
            self.assertTrue(np.all(abs(v) <= abs(s)))
            self.assertTrue(np.all((z + 16 * v) * z >= 0))
