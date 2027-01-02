import unittest

import numpy as np
from rtm_repair_memooriginbound_policy import K, design


class Budget(unittest.TestCase):
    def test_design(self):
        d = design(10)
        self.assertEqual(d["belief"].shape, (3, 10, 3))
        np.testing.assert_array_equal(
            d["counts"].sum(-1), np.broadcast_to(np.array(K)[:, None, None], (3, 10, 8))
        )
