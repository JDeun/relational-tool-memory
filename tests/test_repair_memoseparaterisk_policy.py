import unittest

import numpy as np
import rtm_repair_memoseparaterisk_policy as p


class Allocation(unittest.TestCase):
    def test_one_eligible(self):
        k = np.arange(5)
        np.testing.assert_array_equal(p.eligible(0, 0, 2, 4, k), [1, 1, 0, 0, 1])
        np.testing.assert_array_equal(p.eligible(1, 3, 4, 2, k), [0, 1, 2, 2, 1])
        np.testing.assert_array_equal(p.eligible(0, 2, 4, 2, k), [0, 0, 2, 2, 1])

    def test_grid(self):
        m = np.zeros((2, 3, 64, 2, 2, 2, 17))
        m[..., 14] = 1
        m[..., 15] = 3
        d = {"testKey": np.ones((64, 2, 2, 2, 2, 3, 19)), "profiles": p.src.TRUST}
        z = {"margins": m, "coef": np.zeros(171), "rates": p.RATES}
        prior = p.parent.policy(d, z)
        x = p.policy(d, z, prior)
        c = x["choice"]
        self.assertEqual(c.shape, (2, 169, 13, 64, 2, 2, 2, 4))
        np.testing.assert_array_equal(c[:, ~x["use"]], 1)
        np.testing.assert_array_equal(c[:, 54, 2, ..., 0], 2)
        np.testing.assert_array_equal(c[:, 54, 2, ..., 3], 2)
        np.testing.assert_array_equal(c[:, 54, 2, ..., 2], 0)
        np.testing.assert_array_equal(c[:, 54, 1, ..., 0], 1)
        np.testing.assert_array_equal(c[:, 54, 1, ..., 1], 2)
