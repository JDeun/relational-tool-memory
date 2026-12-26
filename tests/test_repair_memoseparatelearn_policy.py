import unittest

import numpy as np
import rtm_repair_memoseparatelearn_policy as p


class LearnInputs(unittest.TestCase):
    def test_direction(self):
        key = np.zeros((64, 2, 2, 2, 2, 3, 19))
        key[..., 0, :, 0] = [-2, 3, 1]
        key[..., 1, :, :] = -key[..., 0, :, :]
        coef = np.zeros(171)
        coef[[0, 19, 38]] = 1
        m = np.zeros((2, 3, 64, 2, 2, 2, 17))
        m[..., 8] = 2
        m[..., 0] = 3
        m[..., 14] = 5
        m[..., 15] = 1
        z = {"margins": m, "vote": np.sign(m), "coef": coef}
        d = {"profiles": p.src.TRUST, "testKey": key}
        x, v = p.inputs(d, z)
        np.testing.assert_array_equal(
            x[:, 1, 1, 1, 1, 1], [[3, -2, 2], [3, -2, 2], [2, -2, 3]]
        )
        np.testing.assert_array_equal(v, 1)
        coef[38] = 0
        with self.assertRaises(AssertionError):
            p.inputs(d, z)
