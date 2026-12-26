import unittest

import numpy as np
import rtm_repair_causeuse_policy as p


class Posterior(unittest.TestCase):
    def test_saturated_fallback(self):
        q = np.array([0.0, 1.0])
        z = p.posterior(q, 0, np.ones(2), np.array([1, -1]), 1)
        np.testing.assert_allclose(z.sum(1), 1.0)
        self.assertEqual(z[0, 2:].sum(), 0)
        self.assertEqual(z[1, :2].sum(), 0)

    def test_policy_independence(self):
        r = np.broadcast_to(
            p.H[:, :, None, None] * np.array([1, -1])[None, None, :, None],
            (4, 2, 2, 16),
        )
        q = np.tile(np.linspace(0.1, 0.9, 16), (4, 1))
        est = np.array([np.zeros(17), np.ones(17)])
        a = p.states(q, r, est)
        self.assertTrue((a[..., 2, :] == a[..., 5, :]).all())
        self.assertTrue((a[..., 4, :] == a[..., 6, :]).all())
        np.testing.assert_array_equal(a[:, :, :, :, 0, 1], a[:, :, :, :, 1, 1])
        self.assertTrue(
            (
                a[:, :, :, :, :, 0, :] == np.arange(4)[None, :, None, None, None, None]
            ).all()
        )
        with self.assertRaises(ValueError):
            p.states(q, r, -est)
