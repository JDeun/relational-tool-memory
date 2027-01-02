"""Cross-panel isolation, missing groups, weighted means and nonlinearity."""

import unittest

import numpy as np
import rtm_carry_online_current_trust_crossfit as cf


class CrossFit(unittest.TestCase):
    def setUp(self):
        self.v = np.arange(24, dtype=float).reshape(3, 2, 4)
        self.g = np.array([[0, 2], [0, 1], [0, 1]])
        self.w = np.array([0.75, 0.25])

    def test_weights(self):
        c, g, m = cf.crossfit(self.v, self.g, self.w)
        np.testing.assert_array_equal(c[0, 0], [13.0, 14.0, 15.0, 16.0])
        np.testing.assert_array_equal(g[0, 0], [12.0, 13.0, 14.0, 15.0])
        np.testing.assert_array_equal(g[0, 1], c[0, 1])
        self.assertEqual(m.sum(), 1)

    def test_isolation(self):
        before = cf.crossfit(self.v, self.g, self.w)
        self.v[0] += 1000
        after = cf.crossfit(self.v, self.g, self.w)
        for a, b in zip(before, after, strict=True):
            np.testing.assert_array_equal(a[0], b[0])
        self.assertFalse(np.allclose(before[0][1], after[0][1]))

    def test_constant(self):
        c, g, _ = cf.crossfit(np.ones_like(self.v), self.g, self.w)
        np.testing.assert_array_equal(c, g)
        np.testing.assert_array_equal(g, 1.0)

    def test_vector(self):
        rng = np.random.default_rng(2501)
        x = rng.normal(size=(3, 2, 64, 14))
        t = rng.normal(size=(5, 14))
        active = np.arange(64) >= 5
        a = cf.path(np.tanh(self.v), t, x, active)
        np.testing.assert_array_equal(a[..., :5], 0)
        np.testing.assert_allclose(
            a[..., 5:], cf.joint.predict(self.v, t, x)[..., 5:], atol=1e-14, rtol=0
        )


if __name__ == "__main__":
    unittest.main()
