import unittest

import numpy as np
import rtm_repair_memodaydory_elmtreefinch as b


class Matched(unittest.TestCase):
    def test_rate(self):
        z = np.zeros((32, 4))
        z[:, 0] = 2
        z[:, 2] = -1
        z[:, 3] = 1
        t = b.select(z, np.full(len(z), 0.25))
        np.testing.assert_allclose(b.mix(z, t), 0.25)
        self.assertEqual(t[0], 2)

    def test_current(self):
        s = 216156001
        t = b.net.core.a.c.fit(s + 50)
        r = b.net.core.sensor.learn(s)
        p = b.train(s)
        q = b.trial(s, 0, t, r, p, 48)
        self.assertEqual(q["info"]["signal"][3], q["info"]["verification"][6])
        self.assertEqual(q["scores"]["protected"], q["scores"]["checked"])
        self.assertEqual(q["scores"]["undo"], q["scores"]["dirty"])
        self.assertEqual(len(q["info"]["unseen"]), 112)

    def test_equal_columns(self):
        z = np.ones((64, 4))
        self.assertEqual(b.select(z, -z[:, 0])[:2], (0, 0.0))
