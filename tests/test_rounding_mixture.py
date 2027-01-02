"""Behavioral tests for unsupervised temporal patterns and withheld outcomes."""

import unittest

import numpy as np
import rtm_rounding_mixture as m


class Learning(unittest.TestCase):
    def test_terminal_group_fit_cannot_rewrite_prefix(self):
        rng = np.random.default_rng(20)
        x = rng.integers(2, size=(80, 33))
        a, w = m.mixture(x, 8, True)
        x[:, 32] ^= 1
        b, v = m.mixture(x, 8, True)
        np.testing.assert_array_equal(a[:, :32], b[:, :32])
        np.testing.assert_array_equal(v, w)
        np.testing.assert_allclose(a[:, 32] + b[:, 32], 1, atol=1e-12, rtol=0)

    def test_known_pattern(self):
        x = np.zeros((64, 33), dtype=int)
        x[:32, :16] = 1
        x[32:, 16:] = 1
        # With seed 15 all four sampled rows have the same temporal pattern.
        # Symmetric EM updates cannot split them, even with a balanced training set.
        collapsed, mass = m.mixture(x, 15, slots=4)
        np.testing.assert_allclose(collapsed, 0.5)
        np.testing.assert_allclose(mass, 0.25)
        # With both patterns represented the components separate them.
        theta, prior = m.mixture(x, 17, slots=4)
        w = m.responsibilities(x[:, :32], theta[:, :32], prior)
        p = w @ theta[:, 32]
        self.assertLess(p[:32].max(), 0.15)
        self.assertGreater(p[32:].min(), 0.85)
        np.testing.assert_allclose(w.sum(axis=1), 1)
        self.assertAlmostEqual(prior.sum(), 1)
        with self.assertRaises(ValueError):
            m.responsibilities(x, theta[:, :32], prior)

    def test_schedule_and_no_test_outcomes(self):
        path = m.new_schedule(np.random.default_rng(1), 50)
        self.assertEqual(path.shape, (200, 33))
        self.assertTrue((path[0:50] == path[:50, :1]).all())
        self.assertTrue(((np.diff(path[50:100], axis=1) != 0).sum(1) == 1).all())
        self.assertTrue((np.diff(path[100:150], axis=1) != 0).all())
        self.assertTrue(((np.diff(path[150:], axis=1) != 0).sum(1) == 2).all())
        train, (x, bad, restored), order = m.histories()
        self.assertEqual(train.shape, (8192, 33, 9))
        self.assertEqual(x.shape, (2048, 32, 9))
        self.assertEqual(order.shape, x.shape[:2])
        np.testing.assert_array_equal(bad[:, :31], x[:, :31])
        np.testing.assert_array_equal(restored, x)

    def test_invariant_to_component_order(self):
        rng = np.random.default_rng(3)
        train = rng.integers(2, size=(200, 33))
        theta, mass = m.mixture(train, 4)
        shifted = rng.permutation(len(mass))
        x = train[::7, :32]

        def estimate(p, w):
            return m.responsibilities(x, p[:, :32], w) @ p[:, 32]

        np.testing.assert_allclose(
            estimate(theta, mass),
            estimate(theta[shifted], mass[shifted]),
            atol=1e-12,
            rtol=0,
        )
