import unittest

import numpy as np
import rtm_repair_memocaution_score as s


class TestPath(unittest.TestCase):
    def test_paired(self):
        x = np.ones((21, 2, 64, 5), bool)
        x[:, 0, :, 2] = False
        y = s.summarize(x, x != x[..., 2:3])
        np.testing.assert_array_equal(y["se"][..., 0], 0.5)
        np.testing.assert_array_equal(y["delta"][..., 0], 0.5)
        np.testing.assert_array_equal(y["conditional"][..., 0], 1)
        np.testing.assert_array_equal(y["counts"][..., 2], 0)
        np.testing.assert_array_equal(y["se"][..., 2], 0)

    def test_window(self):
        x = np.ones((21, 2, 64, 5), bool)
        x[10, :, 31:40, 1] = False
        y = s.summarize(x, x != x[..., 2:3])
        np.testing.assert_array_equal(y["window"][:, 1], [1, 0.5, 1])
        self.assertEqual(y["worst"][1], -9 / 64)
        self.assertEqual(y["conditional"][10, 1], 0)
