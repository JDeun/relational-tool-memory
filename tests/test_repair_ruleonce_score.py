import unittest

import numpy as np
import rtm_repair_ruleonce_score as s


class Once(unittest.TestCase):
    def test_single(self):
        g = np.full((2, 12, 8, 5, 251), 0.5)
        g[..., 4, 3] = 0.54
        g[..., 5] = 0.99
        y = s.summarize(g, np.array([True, False]))
        self.assertFalse(y["internal"][0].any())
        self.assertTrue(y["internal"][1, 0].all())
        self.assertFalse(y["internal"][1, 1].any())
        self.assertTrue(y["trust"][0].all())
        g[0, 2, :, 4, 3] = 0.48
        self.assertFalse(s.summarize(g, np.ones(2, bool))["trust"][0].any())
