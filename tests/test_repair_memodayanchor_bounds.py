import unittest

import numpy as np
from rtm_repair_memodayanchor_bounds import bounds


class AgreementTest(unittest.TestCase):
    def test_pair_count(self):
        pred = np.zeros((2, 3, 13, 256, 32), dtype=np.int64)
        rows = np.arange(256).reshape(32, 2, 2, 2)
        target = np.zeros((256, 32), dtype=np.int64)
        # One changed pair per seed for model 0. Two for model 1.
        pred[0, :, 0, :2, 0] = 1
        pred[1, :, 4, [0, 2], 0] = 1
        np.testing.assert_allclose(
            bounds(pred, rows, target) * 8192, [[2, 2, -2, -2], [2, 4, 2, 4]]
        )
        rows.flat[0] = 1
        with self.assertRaises(ValueError):
            bounds(pred, rows, target)
