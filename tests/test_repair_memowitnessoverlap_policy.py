import unittest

import numpy as np
from rtm_repair_memowitnessoverlap_policy import masks


class OverlapTests(unittest.TestCase):
    def test_either_slot_and_group(self):
        x = np.zeros((64, 2), bool)
        x[0, 0] = x[4, 1] = True
        a = x.copy()
        a[:4] = True
        a[9, 0] = True
        m = masks(x, a)
        np.testing.assert_array_equal(m["count"], [64, 62, 58])
        np.testing.assert_array_equal(m["fields"], [16, 16, 15])
        self.assertTrue(m["keep"][2, 5])
        self.assertFalse(m["keep"][1, 4])
        with self.assertRaises(ValueError):
            masks(a, x)
        with self.assertRaises(ValueError):
            masks(x, np.ones_like(a))
