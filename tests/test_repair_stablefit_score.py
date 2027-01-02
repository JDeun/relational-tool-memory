import unittest

import numpy as np
import rtm_repair_stablefit_score as s


class Test(unittest.TestCase):
    def test_ceiling(self):
        index = np.array(list(np.ndindex(8, 2, 8)))
        index[:, 2] %= 2
        z = np.zeros((23, 128, 2, 2))
        np.testing.assert_array_equal(s.upper(z, index), 0.5)
        z[5:9, :, :, 0] = 1
        np.testing.assert_array_equal(s.upper(z, index), 1)

    def test_threshold(self):
        g = np.full((8, 2, 498), 0.6)
        g[..., 0] = 0.63
        out = s.summarize(g, np.full(2, 0.65), np.ones(2, bool))
        self.assertTrue(out["both"])
        np.testing.assert_allclose(out["bound"], 0.05)
        with self.assertRaises(ValueError):
            s.summarize(g, np.zeros(2), np.ones(2, bool))
