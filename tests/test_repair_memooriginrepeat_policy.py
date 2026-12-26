import unittest

import numpy as np
from rtm_repair_memooriginrepeat_policy import SEED, design, first


class Fresh(unittest.TestCase):
    def test_four(self):
        self.assertNotEqual(SEED, first.SEED)
        x = design(8)
        np.testing.assert_array_equal(x["counts"].sum(-1), 4)
        self.assertEqual(x["belief"].shape, (8, 3))
