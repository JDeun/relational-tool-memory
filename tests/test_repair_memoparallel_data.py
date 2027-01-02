import unittest

import numpy as np
import rtm_repair_memoparallel_data as d


class Rotation(unittest.TestCase):
    def test_rotations(self):
        t, m = d.rotate()
        self.assertEqual(t.shape, (4, 1024, 2))
        for z in d.TRAIN:
            np.testing.assert_array_equal((t == z).all(2).sum(0), 1)
        np.testing.assert_allclose(m[0, 0], [0.5 * 0.75 * 0.90, 0.5 * 0.25 * 0.10])
        np.testing.assert_allclose(m.sum((1, 2)), 256)

    def test_panel(self):
        x = d.report()[1]
        self.assertEqual(x["trainKey"].shape, (1024, 3, 19))
        self.assertEqual(x["testKey"].shape, (64, 2, 2, 2, 2, 3, 19))
        self.assertEqual(x["general"].shape, (120,))
