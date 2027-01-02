import unittest

import numpy as np
import rtm_repair_farbank_policy as p


class Measured(unittest.TestCase):
    def test_uncorrelated_predictors(self):
        logits = np.zeros((16, 128, 2, 2), np.float32)
        logits[9:11, :, 0, 0] = 1
        logits[13, :, 0, 0] = 1
        logits[14, :, 1, 0] = 1
        logits[15, 0, 0, 0] = 0.5
        single, restore = p.extra({"logits": logits})
        np.testing.assert_array_equal(single[0], 1)
        np.testing.assert_array_equal(single[1], -1)
        np.testing.assert_array_equal(restore, [0.5, 1])

    def test_short(self):
        with self.assertRaises(ValueError):
            p.extra({"logits": np.ones((13, 128, 2, 2))})
