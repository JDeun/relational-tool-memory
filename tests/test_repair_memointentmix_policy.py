import unittest

import numpy as np
import rtm_repair_memointentmix_policy as p


class Freeze(unittest.TestCase):
    def test_no_target_training(self):
        x = np.random.default_rng(9).normal(size=(2, 64, 2, 2, 11))
        a = p.policy({"margins": x})
        x[0, 1:32] *= -9
        b = p.policy({"margins": x})
        np.testing.assert_array_equal(a["weights"][:, 0], b["weights"][:, 0])
        np.testing.assert_array_equal(a["margins"][:, 0], b["margins"][:, 0])
        self.assertFalse(np.array_equal(a["weights"][0, 1], b["weights"][0, 1]))
        np.testing.assert_array_equal(a["margins"][1], b["margins"][1])

    def test_column_isolation(self):
        x = np.zeros((2, 64, 2, 2, 11))
        x[..., 0] = [1, -1]
        a = p.policy({"margins": x})
        np.testing.assert_array_equal(a["vote"][..., 1:3], 0)
        np.testing.assert_array_equal(a["vote"][..., 0], a["vote"][..., 4])
