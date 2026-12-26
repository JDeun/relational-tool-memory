import unittest

import numpy as np
import rtm_repair_latepair_score as s


class Clean(unittest.TestCase):
    def test_gates(self):
        x = np.zeros((2, 118, 128), np.int8)
        index = np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        passed = np.ones(2, bool)
        x[:, 50] = 1 - 2 * index[:, 2]
        r = s.evaluate(x, index, passed)
        np.testing.assert_array_equal(r["both"], [True, False])
        x[:, 50 + 44] = x[:, 50]
        x[:, 50 + 44, :16] = 0
        r = s.evaluate(x, index, passed)
        self.assertFalse(r["both"].any())
        self.assertEqual(r["leave0"][0, 0, 1], 0)
        with self.assertRaises(ValueError):
            s.evaluate(x, np.zeros_like(index), passed)
