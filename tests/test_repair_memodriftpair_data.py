import unittest

import numpy as np
import rtm_repair_memodriftpair_data as p


class TestCases(unittest.TestCase):
    def test_design(self):
        _, d = p.report()
        self.assertEqual(set(p.public(d)), set(p.VISIBLE))
        k = d["keys"][256:].reshape(32, 4, 2, 2, 8)
        match = d["match"].reshape(32, 4, 2, 2)
        self.assertEqual(match[:, 0, 0, 0].sum(), 16)
        np.testing.assert_array_equal(match[:, :, 0], 1 - match[:, :, 1])
        np.testing.assert_array_equal(
            k[:, :, 0, :, [4, 5, 6, 7]], k[:, :, 1, :, [6, 7, 4, 5]]
        )
        self.assertTrue((k[:, :, 0, 0] == k[:, :, 0, 1]).all())
        for g, c, o, q in np.ndindex(32, 4, 2, 2):
            row = k[g, c, o, q]
            col = 4 + 2 * match[g, c, o, q]
            self.assertEqual(
                d["target"][g, c, q], 6 + (row[0] ^ row[col] ^ row[col + 1])
            )
            self.assertEqual(
                d["target"][g, c, q], 6 + int(d["allowed"][g, c, q, row[3], 6])
            )
        np.testing.assert_array_equal((d["target"] == 7).sum(1), 2)
        self.assertFalse(set(d["query"][:256]) & set(d["query"][256:]))
