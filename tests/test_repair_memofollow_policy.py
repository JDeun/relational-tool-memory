import unittest

import numpy as np
import rtm_repair_memofollow_policy as p


class Decisions(unittest.TestCase):
    def test_backbone_mismatch(self):
        bits = np.zeros((256, 8, 5), int)
        with self.assertRaises(AssertionError):
            p.validate({"bits": bits}, {"bits": 1 - bits})

    def test_arms(self):
        self.assertEqual(p.ARMS[8], "common")
        self.assertEqual(len(set(p.ARMS)), len(p.ARMS))
