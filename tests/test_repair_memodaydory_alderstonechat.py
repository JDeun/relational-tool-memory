import unittest

import numpy as np
import rtm_repair_memodaydory_alderstonechat as c


class Certify(unittest.TestCase):
    def test_bound(self):
        a, x, y, d = np.mgrid[0:1:7j, 0:1:7j, 0:1:7j, 0:1:7j]
        u = a * y + (1 - a) * x
        score = lambda t: np.maximum(t * d, 1.0 - t)
        val = (1 - a) * score(x) + a * score(y) - score(u)
        self.assertTrue(np.all(val <= c.ceiling(u, a, x, y, d, 1.0) + 1.0e-12))

    def test_choice(self):
        s = 217356001
        r = c.trial(s + 400, 4, c.core.a.c.fit(s + 50), c.core.sensor.learn(s), 96)
        v = r["info"]["offer"]
        self.assertEqual(v[1], v[2] + v[3])
        self.assertGreater(v[3], 0)
        self.assertEqual(r["scores"]["protected"], r["scores"]["lockedfree"])
        self.assertEqual(len(r["info"]["unseen"]), 36)
