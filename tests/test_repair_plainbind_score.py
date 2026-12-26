import unittest

import numpy as np
import rtm_repair_plainbind_score as score


class PlainGrowth(unittest.TestCase):
    def setUp(self):
        self.rows = np.full((2, 6, 2, 21, 64), 0.5)
        self.pairs = np.arange(128).reshape(64, 2) % 8

    def test_components(self):
        old = self.rows.copy()
        self.rows[:, 2, :, 7] += 0.02
        self.rows[:, 2, :, 14] += 0.03
        self.rows[:, 2, 1, 20] += 0.015
        out = score.compare(self.rows, old, self.pairs, np.ones(2, bool))
        np.testing.assert_allclose(out["delta"][2, 4], -0.01)
        np.testing.assert_allclose(out["delta"][2, 5], 0.03)
        np.testing.assert_array_equal(out["unique"], [True, False])
        self.assertTrue(out["improved"].all())

    def test_group_and_restoration(self):
        old = self.rows.copy()
        self.rows[:, 2, 0, 7] += 0.02
        self.rows[:, 2, 1, 7, ::4] += 0.08
        out = score.compare(self.rows, old, self.pairs, np.array([False, True]))
        self.assertFalse(out["improved"].any())
        self.assertFalse(out["unique"].any())
