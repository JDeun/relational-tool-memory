import unittest

import numpy as np
import rtm_repair_memosymmetry_data as p


class TestSchedule(unittest.TestCase):
    def test_coverage(self):
        d = p.layouts()
        index = d["trainBatches"]
        self.assertEqual(index.shape, (5, 1024))
        np.testing.assert_array_equal(np.sort(index[:4].flatten()), np.arange(4096))
        for ix in index:
            np.testing.assert_array_equal(np.bincount(ix // 1024), 256)
            np.testing.assert_array_equal(np.bincount(ix % 1024 // 16), 16)

    def test_grouping(self):
        for ix in p.layouts()["trainBatches"][:4]:
            g = p.ROWS[ix % 1024].reshape(-1, 4, 5)
            for k in (0, 1, 4):
                self.assertTrue((np.ptp(g[:, :, k], axis=1) == 0).all())
            self.assertTrue((g[:, :, 2] * 2 + g[:, :, 3] == np.arange(4)).all())
            self.assertTrue((np.ptp((ix // 1024).reshape(-1, 4), axis=1) == 0).all())

    def test_fixed(self):
        d = p.layouts()
        np.testing.assert_array_equal(
            d["trainRows"][d["trainBatches"][4, :256]], p.prior.layouts()["trainRows"]
        )
