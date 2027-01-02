import unittest

import numpy as np
import rtm_repair_memoodd_data as p


class TestPlan(unittest.TestCase):
    def test_balanced(self):
        z = p.plan(p.prior.ROWS)
        np.testing.assert_array_equal(np.bincount(z["world"]), 4)
        np.testing.assert_array_equal(np.bincount(z["index"] // 64), 2)
        np.testing.assert_array_equal(z["sign"].sum(0), 0)
        self.assertEqual(len(np.unique(z["sign"], axis=0)), 4)

    def test_order(self):
        with self.assertRaises(ValueError):
            p.plan(p.prior.ROWS[::-1])
