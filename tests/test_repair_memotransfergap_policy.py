import unittest

import numpy as np
import rtm_repair_memotransfergap_policy as p


class Matching(unittest.TestCase):
    def test_order(self):
        m = p.panel.METHODS
        np.testing.assert_array_equal(
            p.pairs(m), [[0, 9, 8, 10], [0, 14, 8, 11], [0, 15, 8, 12], [0, 16, 8, 13]]
        )
        np.testing.assert_array_equal(p.pairs(m[::-1]), 16 - p.pairs(m))
        with self.assertRaises(ValueError):
            p.pairs(m + m)
