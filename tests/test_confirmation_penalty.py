import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_penalty as m


class PenaltyTest(unittest.TestCase):
    def test_kink(self):
        x, cert = m.minimize(np.array([[1.0, 1.0]]), np.array([[[1.0, -2.0]]]), 1)
        self.assertLess(abs(x[0]), 1e-9)
        self.assertAlmostEqual(cert["weights"][0], 0.5, places=8)
        self.assertLessEqual(cert["lower"], 1e-12)
        self.assertGreaterEqual(cert["upper"], -1e-12)

    def test_edges(self):
        z = np.array([[1.0, 1.0]])
        for shift, target, w in [(8.0, 1 / 1.05, 0), (-0.5, 0.5 / 2.05, 1)]:
            x, cert = m.minimize(z, np.array([[[1.0, shift]]]), 1)
            self.assertAlmostEqual(x[0], target, places=7)
            self.assertAlmostEqual(cert["weights"][0], w, places=7)

    def test_grid(self):
        base = np.array([[1.5, 0.4]])
        windows = np.array([[[0.6, 0.2]], [[0.3, -0.1]], [[2.0, 0.1]]])
        x, cert = m.minimize(base, windows, 1)
        z = np.linspace(-1, 1, 100001)
        losses = (
            1.55 * z * z
            - 0.8 * z
            + np.maximum(0, windows[:, 0, :1] * z * z - 2 * windows[:, 0, 1:] * z).mean(
                0
            )
        )
        self.assertGreaterEqual(losses.min(), cert["lower"] - 1e-13)
        self.assertLess(abs(x[0] - z[losses.argmin()]), 2e-5)

    def test_multivariate(self):
        rng = np.random.default_rng(5525)

        def sample():
            x = rng.normal(size=(32, 13))
            return x.T @ np.column_stack((x, rng.normal(size=32)))

        base = sample()
        groups = np.stack([sample() for _ in range(40)])
        beta, cert = m.minimize(base, groups, 32)
        self.assertLessEqual(cert["gap"], m.TOL)
        weights = np.array(cert["weights"])
        self.assertTrue(((weights >= 0) & (weights <= 1 / 40)).all())
        h = base + np.tensordot(weights, groups, axes=1)
        np.testing.assert_allclose(
            (h[:, :-1] + 0.05 * np.eye(13)) @ beta, h[:, -1], rtol=0, atol=1e-10
        )
        self.assertLessEqual(cert["upper"], 0.0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            m.minimize(np.zeros((1, 2)), np.zeros((0, 1, 2)))

    def test_box_release(self):
        q = np.array([[1.0, -0.8], [-0.8, 1.0]])
        w = np.zeros(2)
        step = m.box_step(w, np.array([0.9, -0.2]), q, 1.0)
        np.testing.assert_allclose(step, [1.0, 0.6], atol=1e-8, rtol=0)
        mat = np.ones((3, 3))
        x = m.box_step(np.zeros(3), np.ones(3), mat, 1.0)
        self.assertAlmostEqual(float(x.sum()), 1.0, places=7)
