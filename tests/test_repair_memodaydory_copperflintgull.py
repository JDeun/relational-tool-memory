import unittest

import numpy as np
import rtm_repair_memodaydory_copperflintgull as b


class Trust(unittest.TestCase):
    def test_trust(self):
        y = np.ones(64)
        self.assertEqual(b.trust(y, y), (32, 0, 1154, 1156))
        self.assertEqual(b.trust(y, -y), (32, 32, -32, 34))
        self.assertEqual(b.trust(y, y * (-1.0) ** np.arange(64)), (32, 16, 0, 34))
        self.assertEqual(b.trust(0 * y, 0 * y), (0, 0, 2, 4))

    def test_restore(self):
        s = 222156001
        x = b.trial(s, 0, b.core.a.c.fit(s + 50), b.core.sensor.learn(s), 64)
        self.assertEqual(x["scores"]["dirty"], x["scores"]["undo"])
        self.assertEqual(x["info"]["reviews"][::8], [64, 64, 64, 256, 64])
        self.assertEqual(len(x["info"]["unseen"]), 92)
        self.assertEqual(len(x["info"]["audit"]), 12)
        self.assertEqual(len(x["info"]["opstats"]), 14)
        self.assertEqual(x["info"]["opstats"][0], 64)
