import unittest

import numpy as np
import rtm_repair_memoorbit_policy as p


class TestPair(unittest.TestCase):
    def test_orbit(self):
        m = np.zeros((2, 64, 8, 4, 18))
        m[:, :, 0, 0, 0] = 2
        m[:, :, 1, 0, 0] = 8
        m[:, :, 2, 0, 0] = 4
        m[:, :, 3, 0, 0] = 6
        z = p.policy({"margins": m, "vote": p.prior.choose(m)})
        np.testing.assert_allclose(z["margins"][:, 0, 0, 0, 0, 0], [2, 4, -1, -3, -1])
        np.testing.assert_array_equal(z["vote"][:, :, :, 4:], 0)
        np.testing.assert_array_equal(z["vote"][..., 1:, :], 0)
        np.testing.assert_array_equal(z["displays"], [2, 4, 4, 4, 8])

    def test_unmatched(self):
        m = np.zeros((2, 64, 8, 4, 18))
        with self.assertRaises(AssertionError):
            p.policy({"margins": m, "vote": np.ones_like(m)})
