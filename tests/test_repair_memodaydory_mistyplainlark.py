import unittest

import numpy as np
import rtm_repair_memodaydory_mistyplainlark as x
from rtm_repair_memodaydory_granitepondtern import observations


class FollowUp(unittest.TestCase):
    def test_target(self):
        t = np.array([[1.0, -1.0, 1.0, -1.0]])
        q = np.array([[1.0, 1.0, -1.0, -1.0], [0.5, -0.5, 0.5, -0.5]])
        v, l = x.score(t, q, np.full(4, 0.25), np.full(2, 0.6), np.full(2, 0.3))
        self.assertEqual(l.argmax(), 0)
        self.assertEqual(v.argmax(), 1)
        self.assertAlmostEqual(v[1], 0.0375)
        self.assertEqual(v[0], 0.0)

    def test_unseen(self):
        s = 211356003
        for k in range(8):
            R, _, _, _, ask, _ = x.model.device(s + 100 * k, k)
            d, h, _ = observations(s + 100 * k, R, ask)
            for p, q in zip((h, *d[:2]), x.options(s + 100 * k, R), strict=True):
                np.testing.assert_array_equal(p, q)

    def test_plan(self):
        z = 211356010
        w = x.core.a.c.fit(z + 50)
        for k in (1, 3, 4, 7):
            r = x.trial(z + 100 * k, k, w, x.core.sensor.learn(z), 48)
            self.assertEqual(len(r["info"]["unseen"]), 40)
            a = r["info"]["planning"]
            self.assertGreaterEqual(a[3], a[5])
            self.assertEqual(len(a), 18)
