import unittest

import numpy as np
import rtm_repair_memofield_policy as p


class Isolation(unittest.TestCase):
    def test_single(self):
        train = np.zeros((512, 2))
        train[:, 0] = np.arange(512) // 4 % 2
        r = {
            "trainBase": train,
            "testBase": train.copy(),
            "kernel": np.zeros((512, 512)),
            "replaced": np.zeros((512, 4, 2)),
            "repeatError": np.zeros(1),
            "replayError": np.zeros(1),
        }
        m = p.decisions(r)
        np.testing.assert_array_equal(m[..., 2], 0)
        r["testBase"][1] = [4, 0]
        n = p.decisions(r)
        np.testing.assert_array_equal(m[0, 0, 0, 0, :9], n[0, 0, 0, 0, :9])
        self.assertEqual(n[0, 0, 0, 0, -1], -2)
        r["repeatError"][0] = 0.01
        with self.assertRaises(ValueError):
            p.decisions(r)
