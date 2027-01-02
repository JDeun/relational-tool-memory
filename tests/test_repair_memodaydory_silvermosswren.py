import unittest

import numpy as np
import rtm_repair_memodaydory_silvermosswren as t


class Decompose(unittest.TestCase):
    def test_residual(self):
        self.assertEqual(t.rational(), ["3/4", "69/68", "135/136", "45/46"])

    def test_structure(self):
        r = t.RATIO[:, 0]
        t.close(t.m.PRIOR @ r, np.ones(10))
        self.assertEqual(int((r[1:] > 0).sum()), 72)

    def test_missing(self):
        h = np.zeros((5, 10))
        events = [(np.array([], int), np.empty((0, 5)))] * 3
        q = t.m.replay(h, events)
        stat = t.split(h, events, 1, 1, -1, q)
        self.assertEqual(stat["category"], "absent")
        t.close(stat["terms"][1:4], np.zeros(3))

    def test_live(self):
        seed = 247166001
        trained = t.m.d.fit_shared(seed)
        k = 3
        model = (trained, t.m.d.fit_one(seed + 100 * k, k, trained)[1])
        for off in (90, 95):
            r = t.execute(seed + off + 100 * k, k, model, off == 95)
            self.assertTrue(r["calls"])
