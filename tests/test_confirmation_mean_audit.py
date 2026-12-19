import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_mean_audit as m


class MeanTest(unittest.TestCase):
    def test_identity(self):
        x, c, u, v = np.random.default_rng(5523).uniform(size=(4, 9, 17))
        for t in np.linspace(0, 1, 9):
            s = u * t + v * (1 - t)
            audit = m.audit(x, c, s, u, v)
            np.testing.assert_allclose(
                audit[..., 0], (s - c) ** 2 - (s - x) ** 2, atol=1e-14
            )
            self.assertTrue((audit[..., 0] >= audit[..., 3] - 1e-14).all())
            self.assertTrue((audit[..., 0] <= audit[..., 4] + 1e-14).all())

    def test_radius(self):
        vals = np.array(
            [
                [0.0, 0.0, 0.0, 0.4, 0.5, 1.0],
                [0.6, 0.0, 0.0, 0.2, 0.3, 2.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        )
        np.testing.assert_allclose(
            m.departures(vals), [[0.4, 0, 0.4], [0, 0.3, 0.15], [0, 0, 0]]
        )
        vals[2, 0] = 0.01
        with self.assertRaises(ValueError):
            m.departures(vals)

    def test_convex(self):
        p, c, u, v = np.random.default_rng(5524).uniform(size=(4, 8, 11))
        cap = m.ceilings(p, c, u, v)
        near = np.clip(c, np.minimum(u, v), np.maximum(u, v))
        far = np.clip(2 * near - c, 0, 1)
        for t in np.linspace(0, 1, 21):
            s = u * t + (1 - t) * v
            self.assertTrue(((s - p) ** 2 <= cap[..., 5] + 1e-14).all())
            for b in np.linspace(0, 1, 25):
                x = c + b * (far - c)
                self.assertTrue(
                    ((s - p) ** 2 - (s - x) ** 2 <= cap[..., 2] + 1e-14).all()
                )

    def test_collapse(self):
        c = np.array([0.5])
        cap = m.ceilings(c, c, c - 0.1, c + 0.1)
        np.testing.assert_allclose(cap, [[0, 0, 0, 0.01, 0.01, 0.01]], atol=1e-14)

    def test_shared_probabilities(self):
        rng = np.random.default_rng(55231)
        p, u, v = rng.uniform(size=(3, 8))
        c = rng.uniform(size=(3, 8))
        cap = m.ceilings(p, c, u, v)
        expected = np.stack([m.ceilings(p, x, u, v) for x in c])
        np.testing.assert_array_equal(cap, expected)
        self.assertEqual(cap.shape, (3, 8, 6))
        np.testing.assert_array_equal(cap[0, :, 3:], cap[2, :, 3:])
