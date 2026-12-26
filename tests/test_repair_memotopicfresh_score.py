import unittest

import numpy as np
from rtm_repair_memotopicfresh_score import preview


class Queries(unittest.TestCase):
    def test_first_only(self):
        d = {
            "rows": np.arange(128) ^ 2,
            "preferred": ["amber"] * 128,
            "transport": ["mcp"] * 128,
            "site": ["south"] * 128,
            "mode": np.arange(128),
        }
        chosen = np.zeros((2, 32, 16), bool)
        chosen[:, :8] = True
        indices = []

        def check(t, s, p, r, l, q):
            self.assertEqual((t, s, p, l, q), ("mcp", "south", "amber", "amber", 7))
            indices.append(r)
            return True

        z = preview(d, chosen, check)
        np.testing.assert_array_equal(z, np.where(chosen, 1, -1))
        self.assertEqual(len(indices), 256)
        self.assertEqual(set(indices), set(range(2, 32, 4)))
