import unittest

import numpy as np
import rtm_repair_outcome_past as src


class HistoricalTests(unittest.TestCase):
    def test_equal(self):
        h = np.ones((2, 3, 1, 2, 2, 2)) * 0.1
        h[..., 1, :] *= -1
        a = np.ones((3, 1, 2))
        np.testing.assert_array_equal(src.learn(h, a, a)["p"], 0.5)

    def test_direction(self):
        h = np.ones((2, 3, 1, 2, 2, 2)) * 0.3
        a = np.ones((3, 1, 2))
        self.assertTrue((src.learn(h, a, a)["p"] > 0.5).all())
        self.assertTrue((src.learn(h, a, 1 - a)["p"] < 0.5).all())
        with self.assertRaises(ValueError):
            src.learn(h, a, a * 2)
