import unittest

import numpy as np
from rtm_repair_orientuse_verify import usage


class Budget(unittest.TestCase):
    def test_quota(self):
        index = np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        h = np.ones((4, 16))
        live = np.zeros((4, 2, 2, 11, 128), bool)
        for j in (1, 5, 10):
            live[:, :, :, j, ::8] = True
        a, b = usage(index, h, h, live)
        self.assertEqual(a.sum(), 3 * 256)
        self.assertEqual(b.sum(), 7 * 256)
        with self.assertRaises(ValueError):
            usage(index, h, 0.5 * h, live)
