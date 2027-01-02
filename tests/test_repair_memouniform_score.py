import unittest

import numpy as np
import rtm_repair_memouniform_score as s


class TestTrial(unittest.TestCase):
    def test_constant(self):
        a = np.broadcast_to(np.array([1.0, 0.0, 0.25]), (256, 3))
        m, c, f, _ = s.integrate(a)
        np.testing.assert_allclose(m[0, :, 0, 0], 0.75 + np.arange(21) / 80)
        np.testing.assert_allclose(m[..., 2, 0], 0.8125)
        np.testing.assert_allclose(c, 1.25)
        np.testing.assert_allclose(f[..., 2], 0.8125)

    def test_perturb(self):
        a = np.zeros((256, 3))
        a[1, 0] = 1
        with self.assertRaises(AssertionError):
            s.integrate(a)

    def test_recover(self):
        z = s.p.policy({"action": np.zeros((5, 256, 256, 4))})
        n = s.evaluate({"vote": np.zeros((2, 64, 8, 4, 17), np.int8)}, z)
        r = np.einsum("ij,ijk->ik", s.distribution(), n["forced"])
        np.testing.assert_allclose(r, n["restore"][np.arange(21), np.arange(21)])
        np.testing.assert_allclose(n["response"], 0.5)
