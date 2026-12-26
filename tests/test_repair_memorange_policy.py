import unittest

import numpy as np
import rtm_repair_memorange_policy as p
from test_repair_memosigned_policy import panel


def example():
    x = p.prior.policy(*panel())
    return x, p.policy(x, p.audit.policy(x))


class ActionTest(unittest.TestCase):
    def test_invariance(self):
        x, z = example()
        v = z["actions"]
        self.assertEqual(v.shape, (2, 2, 32, 8, 2, 2, 5))
        np.testing.assert_array_equal(v[..., 0, 3], v[..., 1, 3])
        np.testing.assert_array_equal(v[:, :, :, :, 0, :, 4], v[:, :, :, :, 1, :, 4])
        np.testing.assert_array_equal(v[:, 0, ..., :3], x["paths"][..., 0])

    def test_truth(self):
        x, _ = example()
        x["margin"][..., 5, :, 0] = 99.0
        with self.assertRaises(AssertionError):
            p.actions(x)
