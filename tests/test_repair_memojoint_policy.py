import unittest

import numpy as np
import rtm_repair_memobranch_policy as b
import rtm_repair_memojoint_policy as p
from test_repair_memobranch_policy import fake


class DecomposeTest(unittest.TestCase):
    def test_channels(self):
        d, r = fake()
        z = b.policy(d, r)
        x = p.policy(r, z)
        np.testing.assert_array_equal(
            x["margin"][..., 1], x["margin"][..., 2] + x["margin"][..., 3]
        )
        z["channels"][:] = 0
        with self.assertRaises(ValueError):
            p.policy(r, z)

    def test_control(self):
        x = np.zeros((13, 2, 1024, 2))
        x[:] = 1
        x[1, :, ::2, 0] += 4
        x[11, :, ::2, 0] += 2
        x[12, :, 1::2, 0] += 3
        z = p.read({"logits": x})
        np.testing.assert_allclose(z[0, 0, 0, 0, 0], [4, -1, 2, -3, 1.5, -2])
        x[0, 0, 0, 0] += 1
        with self.assertRaises(ValueError):
            p.read({"logits": x})
