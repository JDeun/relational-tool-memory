import unittest

import numpy as np
import rtm_repair_ruletransfer_score as s


class Transfer(unittest.TestCase):
    def test_opposite(self):
        g = np.full((2, 2, 12, 8, 251), 0.5)
        g[0, ..., 3] = 0.55
        g[1, ..., 7] = 0.53
        f = {"choice": np.full((2, 2, 2), 7), "short": np.ones((2, 2, 3, 245), bool)}
        x = s.transfer(g, f)
        np.testing.assert_allclose(x["gap"][0], -0.03)
        self.assertTrue(x["passed"][1].all())
        np.testing.assert_allclose(x["bounds"][0, 0, 0], [0.5, 0.53, 245, 245])

    def test_changes(self):
        idx = np.array(list(np.ndindex(8, 2, 8)))
        idx[:, 2] %= 2
        raw = np.zeros((2, 4, 2, 128, 251), np.int8)
        raw[:, :, :, :, 3] = 1
        raw[:, :, :, :, 250] = -1
        mix = np.full((12, 16, 2, 4), 0.125)
        np.testing.assert_allclose(s.paired(idx, raw, mix), 0.5)
