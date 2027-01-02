import unittest

import numpy as np
import rtm_repair_memoretrust_score as s


class TrustScore(unittest.TestCase):
    def test_follow(self):
        a = np.full((2, 5, 2, 16, 3, 5), 0.5)
        a[0, ..., 2] = 1
        a[1, ..., 2] = 0
        z = s.p.policy()
        y = s.evaluate({"riskgroups": a}, z)
        g = y["groups"]
        np.testing.assert_allclose(g[..., 2], 0.5)
        np.testing.assert_allclose(g[..., 4], 1)
        np.testing.assert_allclose(g[:, 1, 0, :2, ..., 3], 1)
        np.testing.assert_allclose(g[:, 1, 0, 2:, ..., 3], 0)
        np.testing.assert_allclose(g[:, 3, ..., 3], 0.5)
        np.testing.assert_allclose(y["reuse"], g[:, 2, :, 2, 0, 0, 0, :2])
        np.testing.assert_array_equal(y["againstDirect"], 1)
        self.assertFalse(y["superior"].any())

    def test_invalid(self):
        with self.assertRaises(ValueError):
            s.evaluate({"riskgroups": np.zeros((2, 4))}, {})

    def test_paired(self):
        x = np.ones((2, 16, 2))
        np.testing.assert_array_equal(s.adjusted(x), 8 / 65536)
        x[:, ::2] *= -1
        np.testing.assert_array_equal(s.adjusted(x), 1)
