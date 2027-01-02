import unittest

import numpy as np
import rtm_repair_ordercue_verify as v


class Compare(unittest.TestCase):
    def test_summary(self):
        a = np.random.default_rng(7338).random((14, 8, 8, 2, 85))
        for x, y in zip(v.blind(a), v.s.blind(a), strict=True):
            np.testing.assert_allclose(x, y)
