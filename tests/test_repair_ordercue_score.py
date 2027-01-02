import unittest

import numpy as np
import rtm_repair_ordercue_score as s


class Blind(unittest.TestCase):
    def test_no_target_or_shift(self):
        a = np.zeros((14, 8, 2, 2, 85))
        a[:12, 1:, 0, :, 6] = 0.5
        a[:, :, 0, :, 2] = 0.6
        j, gap, ok = s.blind(a)
        self.assertTrue(ok.all())
        self.assertTrue((j == 2).all())
        np.testing.assert_allclose(gap[:12, 1:], 0.1)
        a[:, 0, 0, :, 5] = 1
        a[12:, :, :, 0, 8] = 1
        self.assertTrue((s.blind(a)[0][0] == 2).all())
