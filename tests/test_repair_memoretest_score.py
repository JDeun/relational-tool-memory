import unittest

import numpy as np
import rtm_repair_memoretest_score as s


class TestGates(unittest.TestCase):
    def test_minima(self):
        x = np.zeros((7, 4, 64, 5), bool)
        x[:, :, :32] = 1
        x[:, :, :34, 3] = 1
        x[0, :, 31, 1] = 0
        r = np.zeros((7, 5, 2, 20))
        r[:, 3] = 1
        y = s.group(x, x != x[..., 2:3], r)
        self.assertTrue(y["passed"])
        self.assertTrue(y["bounded"])
        np.testing.assert_array_equal(
            y["limits"], [[2 / 64, 2 / 64], [-1 / 64, -1 / 64]]
        )
        self.assertEqual(y["precision"][3], 1.0)

    def test_wide(self):
        x = np.zeros((7, 4, 64, 5), bool)
        x[:, 0, :, 3] = 1
        x[:, 0, :8, 2] = 1
        y = s.group(x, x != x[..., 2:3], np.zeros((7, 5, 2, 20)))
        self.assertLess(y["limits"][0, 0], 0)
        self.assertLess(y["limits"][0, 0], y["floor"][3])
        self.assertFalse(y["bounded"])

    def test_shape(self):
        with self.assertRaises(ValueError):
            s.evaluate({}, {"truth": np.zeros(1), "pick": np.zeros(1)})
