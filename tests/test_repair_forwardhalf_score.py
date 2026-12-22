import unittest

import numpy as np
import rtm_repair_forwardhalf_score as s


class Selection(unittest.TestCase):
    def test_bound(self):
        x = s.inclusion(s.p.allocation())
        np.testing.assert_allclose(x[..., 1], 0.5)
        b = s.bound(x)
        np.testing.assert_allclose(
            b[:3], 0.5 + (0.5 - s.ENV[:3, 1:]) / 2 + np.zeros((3, 3))
        )
        self.assertTrue(np.all(np.diff(b, axis=1) <= 1e-12))
        with self.assertRaises(AssertionError):
            s.inclusion(np.zeros_like(s.p.allocation()))

    def test_gates(self):
        g = np.full((2, 12, 8, 3, 3), 0.50)
        g[..., 0, 0] = 0.55
        zeros = np.zeros((2, 12, 8))

        def go():
            return s.gates(g, zeros, zeros, np.array([True, False]))

        self.assertTrue(go()["priority"][0].all())
        self.assertFalse(go()["internal"][1].any())
        g[:, 4, :, 1, 0] = 0.57
        self.assertFalse(go()["priority"][0, 0])
        self.assertTrue(go()["priority"][0, 1])
