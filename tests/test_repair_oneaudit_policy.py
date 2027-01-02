import unittest

import numpy as np
import rtm_repair_oneaudit_policy as p


class Check(unittest.TestCase):
    def test_relative(self):
        for agree, r in [(True, 1), (False, -1)]:
            reply = "X" if agree else "Y"
            self.assertEqual(p.correct("adaptive", -2, 0, "X", reply).tolist(), [r, -r])
            self.assertEqual(p.correct("adaptive", 0, 1, "X", reply).tolist(), [0, r])
            self.assertEqual(
                p.correct("alwaysPropagate", 1, 1, "X", reply).tolist(), [r, r]
            )
            self.assertEqual(
                p.correct("correctTested", 0, 0, "X", reply).tolist(), [r, 1]
            )
        with self.assertRaises(ValueError):
            p.correct("adaptive", 2, 0, "X", "X")

    def test_live(self):
        s = np.repeat(np.arange(16), 8)
        a = np.ones((4, 2, 6, 16, 2), int)
        d = np.zeros((4, 2, 6, 128), np.int8)
        d[:, :, 1, 1::8] = -1
        internal = np.ones((2, 6, 128), np.int8)
        text = np.zeros((6, 12, 128))
        state, choice = p.replay(a, d, s, internal, text)
        np.testing.assert_array_equal(state[:, 0, 0, 0], np.arange(4))
        self.assertTrue((choice[:, :, :, 1, :, 1::8] == -1).all())
        self.assertTrue((choice[:, :, :, 0, 1:] == 0).all())
        self.assertTrue((choice[:, :, :, 0, 0] == 1).all())
        a[2, 0, 0, 0] = 0
        with self.assertRaises(ValueError):
            p.replay(a, d, s, internal, text)

    def test_budget(self):
        for s in (-1, 0, 1):
            self.assertEqual(p.plan("adaptive", s), "live" if s > 0 else "past")
            self.assertEqual(p.plan("none", s), "skip")
            self.assertEqual(p.plan("alwaysLive", s), "live")
