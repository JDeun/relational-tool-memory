import unittest

import numpy as np
import rtm_repair_memodaydory_hollycreekauk as e


class Ledger(unittest.TestCase):
    def test_tie(self):
        j, k = e.winner(np.zeros((9, 42), np.int64))
        self.assertEqual(j, 1)
        np.testing.assert_array_equal(k, [0, 1])

    def test_sign(self):
        for n in (1, 64, 256):
            x = np.ones((768, 42), np.int64)
            x[:n, 0] = -1
            t = np.ones((768, 9), np.int64)
            t[:n, 2] = -1
            C = t.T @ np.ones_like(x)
            C1 = C - 2 * t[:n].T @ np.ones_like(x[:n])
            self.assertEqual(e.winner(C)[0], 1)
            self.assertEqual(e.winner(C1)[0], 2)

    def test_recovery(self):
        s = 210156001
        w = e.core.a.c.fit(s + 50)
        for k in (0, 2, 7):
            row = e.trial(s + 100 * k, k, w, e.core.sensor.learn(s), 48)
            self.assertEqual(row["scores"]["manyold"], row["scores"]["repeated"])
            self.assertEqual(row["info"]["impact"][-3:], [0, 0, 0])
            self.assertEqual(len(row["info"]["unseen"]), 48)
