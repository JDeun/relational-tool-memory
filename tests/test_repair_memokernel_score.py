import unittest

import numpy as np
import rtm_repair_memokernel_score as s


class TestKernelScore(unittest.TestCase):
    def setUp(self):
        v = np.repeat(
            np.broadcast_to(s.target()[None, ..., None], (2, 4, 1024, 1)), 20, -1
        )
        self.x = {"vote": v, "margins": v * 1.0}
        self.z = {"vote": v[..., :4].copy(), "margin": v[..., :4] * 1.0}

    def test_identity(self):
        y = s.evaluate(self.z, self.x)
        for k in ("passed", "lowerOK", "agreement", "r2"):
            np.testing.assert_array_equal(y[k], 1)
        np.testing.assert_array_equal(y["ci"], 0)

    def test_miss(self):
        for a in self.z.values():
            a[0, ..., 0] *= -1
        y = s.evaluate(self.z, self.x)
        np.testing.assert_array_equal(y["damage"][:, 0], [1, 0])
        np.testing.assert_array_equal(y["passed"], [False, True])

    def test_tie(self):
        for a in self.x.values():
            a[0, 0, :, 1] = 0
        y = s.evaluate(self.z, self.x)
        self.assertEqual(y["repair"][0, 1], 0.125)
        self.assertFalse(y["passed"][0])

    def test_tamper(self):
        self.z["vote"][0, 0, 0, 0] = 0
        with self.assertRaises(AssertionError):
            s.evaluate(self.z, self.x)
