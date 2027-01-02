import unittest

import numpy as np
import rtm_repair_memodaydory_autumnridgepipit as b


class Repair(unittest.TestCase):
    def test_rank(self):
        y = np.arange(256) % 2
        order = np.arange(256)
        z = b.select("live", None, None, (None, None, y), order)
        np.testing.assert_array_equal(z, order[1:128:2])

    def test_restore(self):
        s = 218156001
        x = b.trial(s, 0, b.core.a.c.fit(s + 50), b.core.sensor.learn(s), 64)
        self.assertEqual(x["scores"]["dirty"], x["scores"]["undo"])
        self.assertEqual(x["info"]["reviews"][::8], [64, 64, 64, 256])
        self.assertEqual(len(x["info"]["unseen"]), 80)
