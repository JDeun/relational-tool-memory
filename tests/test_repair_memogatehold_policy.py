import unittest

import numpy as np
import rtm_repair_memogatehold_policy as p


class Freeze(unittest.TestCase):
    def test_changed(self):
        w = np.zeros((3, 3, 2, 14))
        with self.assertRaises(AssertionError):
            p.policy({"gateWeights": w}, [], [], {"weights": w + 1})

    def test_reapply(self):
        profile = p.gate.audits()[2]
        d = {
            "profiles": p.src.TRUST,
            "testKey": np.zeros((64, 2, 2, 2, 2, 3, 19)),
            "runs": np.zeros((64, 3, 3), int),
        }
        d["runs"][:, :, 2] = 1
        m = np.ones((2, 3, 64, 2, 2, 2, 17))
        m[..., 8:14] = 0
        m[..., 0, :, 14] = -1
        x = {
            "profile": profile,
            "rates": p.gate.RATES,
            "coef": np.zeros(171),
            "margins": m,
            "vote": np.sign(m),
        }
        w = np.zeros((3, 3, 2, 14))
        w[:, :, 0, 0] = 1
        a = p.gate.apply(d, x, w)
        np.testing.assert_array_equal(a[:2, ..., 0, :, :], 1)
        np.testing.assert_array_equal(a[:2, ..., 1, :, :], 0)
        np.testing.assert_array_equal(a[2], 0)
