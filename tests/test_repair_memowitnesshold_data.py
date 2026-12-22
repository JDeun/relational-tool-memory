import unittest

import numpy as np
import rtm_repair_memowitnesshold_data as p


class WitnessDataset(unittest.TestCase):
    def test_transfer(self):
        meta, d = p.report()
        self.assertEqual(len(set(d["groups"])), 16)
        self.assertEqual(len(set(d["runs"][:, :, 0].ravel())), 192)
        np.testing.assert_array_equal(
            d["testKey"][..., 0, :, :], -d["testKey"][..., 1, :, :]
        )
        self.assertEqual(len(np.unique(d["rows"] // 16)), 16)
        self.assertEqual(meta["run"], 8002)
