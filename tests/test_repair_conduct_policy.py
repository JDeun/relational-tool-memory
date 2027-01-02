import unittest

import numpy as np
import rtm_repair_conduct_policy as p


class Test(unittest.TestCase):
    def test_pairs(self):
        x = np.zeros((23, 128, 2, 1))
        raw = {
            "logits": np.zeros((23, 128, 2, 2)),
            "mid": x,
            "signal": np.zeros_like(x),
            "learned": np.repeat(x, 2, axis=-1),
        }
        self.assertEqual(p.matched(raw).shape, (4, 128, 2, 6))
        x[10] = 0.01
        with self.assertRaises(AssertionError):
            p.matched(raw)
