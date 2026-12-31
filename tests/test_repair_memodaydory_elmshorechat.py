import unittest

import numpy as np
import rtm_repair_memodaydory_elmshorechat as r


class Revision(unittest.TestCase):
    def test_bytes(self):
        a = np.array([0.0])
        state, delay = r.copy_state((a, a), [1, 1, 0])
        self.assertEqual(delay, (1, 0))
        a[0] = -0.0
        self.assertFalse(r.same(state, (a, a)))

    def test_repair(self):
        s = 276766001
        weights, _ = r.f.develop(s + 30000, 1)
        model = r.b.reader(s + 40000, weights, 1)
        report = r.trial(s, 4, "switch", True, r.j.h.fit(s), weights, model)
        self.assertLessEqual(report["cost"][0], 54)
        self.assertEqual(report["scores"]["memory"], report["scores"]["direct"])
