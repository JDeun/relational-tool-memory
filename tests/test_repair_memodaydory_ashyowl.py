import unittest

import numpy as np
import rtm_repair_memodaydory_ashyowl as h


class Discovery(unittest.TestCase):
    def test_blind(self):
        y = np.array([int(bool(j & 1) or j & 6 == 6) for j in range(32)])
        table, n, k = h.query(lambda i: (y[i], 1), "adaptive")
        np.testing.assert_array_equal(y, table)
        self.assertEqual(n, k)

    def test_abstain(self):
        self.assertIsNone(h.query(lambda _: (-1, 64), "adaptive")[0])

    def test_full(self):
        s = h.trial(703999892)
        self.assertTrue(all(sum(row[:3]) == 24 for k in s.values() for row in k))
