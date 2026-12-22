import unittest

import numpy as np
import rtm_repair_forwardguard_policy as p


class Trust(unittest.TestCase):
    def test_degenerate(self):
        w = p.law(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
        self.assertEqual(w.shape, (3, 136))
        np.testing.assert_array_equal(w.max(1), 1)
        with self.assertRaises(ValueError):
            p.law(np.array([[0.7, 0.5, 0.2]]))

    def test_posterior(self):
        env = p.environments()
        weights = p.law(env)
        y = p.plans(0.08)
        np.testing.assert_allclose(
            y["posterior"], (weights / weights.sum(0)).T, atol=1e-12, rtol=0
        )
        self.assertFalse((y["allow"][:, 1] & ~y["allow"][:, 0]).any())
