import unittest

import numpy as np
import rtm_repair_memoprecisezero_policy as p


class Classes(unittest.TestCase):
    def test_distinct(self):
        keys = np.zeros((64, 2, 2, 2, 2, 3, 57))
        keys[0, 0, 0, 0, 0, 1, 20] = 0.05
        x = p.policy(
            {
                "testKey": keys,
                "diagKey": np.zeros((36, 3, 57)),
                "diagIndex": np.arange(36),
            },
            [{"diagLogits": np.zeros((36, 13, 2)), "diagNorm": np.zeros(36)}] * 2,
        )
        np.testing.assert_array_equal(x["blank"].sum(1), [256, 255])
        np.testing.assert_array_equal(x["classes"].max(1), [0, 1])

    def test_missing(self):
        with self.assertRaises(ValueError):
            p.policy({"testKey": np.zeros(1)}, [])
