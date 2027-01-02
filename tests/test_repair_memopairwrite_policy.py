import unittest

import numpy as np
from rtm_repair_memopairwrite_policy import inputs


class Inputs(unittest.TestCase):
    def test_all_channels(self):
        keys = np.zeros((1536, 8), int)
        x = {
            "keys": keys,
            "sim": np.zeros((1536, 2, 6)),
            "scale": np.full(6, 1e-6),
            "features": np.column_stack([keys - 1, np.zeros((1536, 12))]),
        }
        for site, n in (("north", 512), ("south", 1024)):
            x[site + "_tokens"] = np.zeros((n, 3, 17), int)
            x[site + "_pastPos"] = np.ones(n, int)
            x[site + "_bits"] = np.arange(2)
            x[site + "_writePositions"] = np.arange(12, 16)
        inputs(x, keys)
        for i in range(3):
            t = x["south_tokens"]
            t[0, i, 1] = 1
            with self.assertRaises(AssertionError):
                inputs(x, keys)
            t[0, i, 1] = 0
