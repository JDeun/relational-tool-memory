import unittest

import numpy as np
from rtm_repair_memowitnessshift_policy import report


class FrozenRules(unittest.TestCase):
    def test_order_and_units(self):
        meta, x = report()
        self.assertEqual(meta["run"], 8017)
        np.testing.assert_array_equal(x["pairs"], [[0, 2], [5, 2], [0, 1]])
        np.testing.assert_array_equal(
            x["limits"] * 1000, [[-2, -2, 150], [-2, -2, 150], [5, 5, 0]]
        )
