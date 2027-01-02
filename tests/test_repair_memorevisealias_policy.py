import unittest

import numpy as np
import rtm_repair_memorevisealias_policy as p


class Tests(unittest.TestCase):
    def test_zero(self):
        x = {
            "trainKey": np.zeros((1024, 57)),
            "testKey": np.full((64, 2, 2, 2, 2, 3, 19), -0.0),
        }
        z = {"vote": np.ones((2, 64, 2, 2, 2, 15))}
        y = p.policy(x, z)
        np.testing.assert_array_equal(y["index"], 0)
        np.testing.assert_array_equal(y["overlap"], True)
        np.testing.assert_array_equal(y["vote"][:, 1::2], -1)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            p.policy({"trainKey": np.zeros(1)}, {})
