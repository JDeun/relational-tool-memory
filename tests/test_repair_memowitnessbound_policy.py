import unittest

import numpy as np
from rtm_repair_memowitnessbound_policy import collapse


class Coarse(unittest.TestCase):
    def test_hidden_identity_and_order(self):
        ep = np.ones((2, 3, 64, 2, 2, 2, 2, 2, 8), np.int8)
        ep[:, :, :32, ..., 1, :] = -1
        ep[:, :, 32:, ..., 0, :] = -1
        w = np.zeros((64, 2, 2, 2, 2), np.int8)
        np.testing.assert_array_equal(collapse(ep, w), 0)
        w[:32] = -1
        d = collapse(ep, w)
        np.testing.assert_array_equal(d[..., 0, :], -0.5)
        np.testing.assert_array_equal(d[..., 1, :], 0.5)
        np.testing.assert_array_equal(d[..., 2, :], 0)
