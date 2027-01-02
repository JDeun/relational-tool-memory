import unittest

import numpy as np
import rtm_repair_memodaydory_riverelmtern as b


class Trust(unittest.TestCase):
    def test_zero(self):
        x = np.ones(96)
        self.assertEqual(b.choose(x, np.ones((96, 3)), x), (0, 0.0, 0.0, 0.0))

    def test_reversal(self):
        x = np.zeros(96)
        j, a, _, l = b.choose(x, np.column_stack([x, x + 1, x - 1]), x - 1, b.LIMIT)
        self.assertEqual(j, 3)
        self.assertAlmostEqual(a, 1 - b.LIMIT / np.sqrt(96))
        self.assertGreater(l, 0.0)

    def test_transfer(self):
        s = 213156001
        p = b.sparse.train(s)
        for k in [0, 7]:
            x = b.trial(
                s + 100 * k,
                k,
                b.net.core.a.c.fit(s + 50),
                b.net.core.sensor.learn(s),
                p,
                48,
            )
            self.assertEqual(x["scores"]["again"], x["scores"]["protected"])
            self.assertEqual(x["scores"]["dirty"], x["scores"]["undo"])
            self.assertEqual(len(x["info"]["unseen"]), 84)
