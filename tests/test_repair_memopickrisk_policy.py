import unittest

import numpy as np
from rtm_repair_memopickrisk_policy import policy, prior


class TestSwitch(unittest.TestCase):
    def test_limit(self):
        s = np.zeros((64, 2, 2, 2, 2, 3, 3, 2), int)
        for i in range(2):
            s[0, ..., i, 0, 0, i] = 3
        x = policy({"support": s}, prior.scores())
        np.testing.assert_array_equal(x["older"][:, 0, ..., 2:], 1)
        np.testing.assert_array_equal(x["older"][:, 1, ..., [0, 2, 3]], 0)
        np.testing.assert_allclose(x["older"][:, 0, ..., 0, :, 0], 1)
        self.assertLess(x["older"][:, 0, ..., 1, :, 0].max(), 1)

    def test_missing(self):
        with self.assertRaises(ValueError):
            policy({"support": np.zeros(1)}, None)
