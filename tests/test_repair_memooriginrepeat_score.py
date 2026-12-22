import unittest

import numpy as np
from rtm_repair_memooriginrepeat_score import interval


class Confidence(unittest.TestCase):
    def test_radius(self):
        a = interval(np.full(32, 0.02))
        b = interval(np.full(128, 0.02))
        self.assertAlmostEqual(a.mean(), 0.02)
        self.assertAlmostEqual(a[1] - 0.02, 2 * (b[1] - 0.02))
