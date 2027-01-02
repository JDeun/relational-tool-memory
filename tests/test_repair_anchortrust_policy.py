import unittest
from itertools import product

import numpy as np
import rtm_repair_anchortrust_policy as policy


class Controls(unittest.TestCase):
    def test_unanimous_is_not_monotone(self):
        x = np.array([[1, 1, 1, 1]])
        self.assertLess(policy.belief(x).item(), policy.belief(x[:, :3]).item())
        self.assertAlmostEqual(policy.belief(x[:, :1]).item(), 0.8)
        self.assertAlmostEqual(policy.belief(x[:, :0]).item(), 0.0)

    def test_first_contradiction(self):
        x = np.array([[1, -1, 0, 0], [0, 0, 0, 0], [1, 1, -1, -1]])
        h, t = policy.freeze(x)
        np.testing.assert_array_equal(h[:, 1], 0)
        np.testing.assert_array_equal(t[:, 1], [4, 0, 4, 4, 4, 4, 4])
        self.assertEqual(h[0, 0], 0)
        self.assertGreater(h[0, 2], 0.9)
        self.assertEqual(h[5, 2], 0)
        self.assertLess(h[6, 2], -0.9)
        self.assertEqual(t[0, 2], 2)
        self.assertEqual(t[2, 2], 1)

    def test_no_future_observations(self):
        obs = np.array(list(product((-1, 0, 1), repeat=4)))
        h, t = policy.freeze(obs)
        for i, j in np.ndindex(h.shape):
            k = t[i, j]
            mask = (obs[:, :k] == obs[j, :k]).all(-1)
            np.testing.assert_array_equal(h[i, mask], h[i, j])
            np.testing.assert_array_equal(t[i, mask], k)
        np.testing.assert_allclose(h, -h[:, ::-1])

    def test_malformed(self):
        for x in [np.array([[2, 0, 0, 1]]), np.array([0, 1]), np.ones((3, 5))]:
            with self.assertRaises(ValueError):
                policy.freeze(x)
        with self.assertRaises(ValueError):
            policy.decode({}, np.array([np.nan]))
