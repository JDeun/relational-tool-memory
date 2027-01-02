import unittest

import numpy as np
import rtm_repair_parity_policy as policy


class PriorTest(unittest.TestCase):
    def test_correlation_reversal(self):
        p = np.array([[0.44, 0.06, 0.06, 0.44]] * 2)
        out = policy.tables(p, np.array([0, 1]))
        np.testing.assert_array_equal(out[0, 0], [[0, 1], [0, 1]])
        np.testing.assert_array_equal(out[3, 0], 0)
        np.testing.assert_array_equal(out[4, 0], [[1, 0], [1, 0]])
        np.testing.assert_array_equal(out[:, 2], 0)

    def test_direction(self):
        p = np.array([[0.03, 0.01, 0.71, 0.25]] * 2)
        out = policy.tables(p, np.array([0, 1]))
        np.testing.assert_array_equal(out[3, 0], [[0, 0], [1, 1]])
        with self.assertRaises(ValueError):
            policy.tables(p, np.array([0, 2]))

    def test_equivalent_signs(self):
        law = np.random.default_rng(10).dirichlet(np.ones(4), 100)
        side = np.arange(100) % 2
        z = policy.tables(law, side)[:, 0]
        ab = policy.src.SIGNS
        mu = (law @ ab)[np.arange(100), 1 - side]
        k = law @ ab.prod(-1)
        for i, r in enumerate(policy.src.RHO / 100):
            sign = (1 - r) * mu[:, None] + (1 - 2 * r) * k[:, None] * [1, -1]
            np.testing.assert_array_equal(z[i], sign < 0)
