import unittest

import numpy as np
import rtm_repair_memodaydory_ripplerocklark as b


class Influence(unittest.TestCase):
    def test_reversal(self):
        s = 220156001
        book = b.Archive(s, 0)
        R, _, M, _, ask, _ = book.device(s, 0, True)
        obs = b.u.collect(s, R, ask, 768, 6)
        log = b.Ledger(R, M, obs)
        _, g, p = b.effects(log, book.suspect)
        for i, z in enumerate(book.suspect):
            h = obs[-1].copy()
            h[z] *= -1
            true, ids = b.winner(b.Ledger(R, M, (*obs[:2], h)).C)
            self.assertEqual(true, g[i])
            np.testing.assert_array_equal(p[i], ids)

    def test_restore(self):
        s = 220156002
        x = b.trial(s, 0, b.core.a.c.fit(s + 50), b.core.sensor.learn(s), 64)
        self.assertEqual(x["scores"]["dirty"], x["scores"]["undo"])
        self.assertEqual(x["info"]["reviews"][::8], [64, 64, 64, 256, 64])
        self.assertEqual(len(x["info"]["unseen"]), 84)
        self.assertEqual(len(x["info"]["audit"]), 8)
