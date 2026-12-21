import unittest

import numpy as np
import rtm_repair_twosided_verify as v


class Check(unittest.TestCase):
    def test_subset(self):
        c = np.ones((2, 2, 82, 3))
        c[..., 0] = 0.2
        v.verify(c, np.ones(2))
        c[1, :, :, :2] = 0.1
        with self.assertRaises(ValueError):
            v.verify(c, np.full(2, 0.1))
