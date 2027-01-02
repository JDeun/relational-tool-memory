import unittest

import numpy as np
import rtm_repair_forward_score as s


class World(unittest.TestCase):
    def test_law(self):
        a = s.law(s.ENV)
        np.testing.assert_allclose(a.sum((2, 3)), 0.5, atol=1e-12)
        np.testing.assert_allclose(a[:, 0], a[:, 1, [1, 0, 3, 2], ::-1])
        self.assertAlmostEqual(a[0, 0, 0, 1], 0.25 * 0.05 / 2)
        self.assertAlmostEqual(a[-1, 1, 1, 1], 0.95 * 0.65 / 2)

    def test_reselect(self):
        g = np.full((2, 12, 8, 252), 0.5)
        g[..., 5] = 0.53
        valid = np.array([True, False])
        self.assertTrue(s.summary(g, valid)["internal"][0].all())
        g[:, :, 0, 251] = 0
        g[:, :, 1:, 251] = 0.53
        y = s.summary(g, valid)
        self.assertTrue(y["trust"][0].all())
        self.assertFalse(y["trust"][1].any())
        self.assertFalse(y["internal"][0, -1])
        self.assertTrue(y["gaps"][0, 0, -1] > 0.01)

    def test_no_leakage(self):
        idx = np.array(list(np.ndindex(8, 2, 8)))
        raw = np.zeros((2, 4, 2, 128, 252), np.int8)
        raw[:, :, 0] = 1
        raw[:, :, 1] = -1
        truth = np.tile(np.array([1, -1])[:, None], 128)
        f = {"raw": raw, "passed": np.ones(2, bool)}
        y = s.integrate(idx, truth, f)
        np.testing.assert_allclose(y["groups"][0, :, 0, 1], 1 - s.ENV[:, 1])
        np.testing.assert_allclose(y["clean"], 1)
        with self.assertRaises(ValueError):
            s.integrate(idx, abs(truth), f)
