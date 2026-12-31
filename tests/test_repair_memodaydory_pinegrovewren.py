import unittest

import numpy as np
import rtm_repair_memodaydory_pinegrovewren as r


class Autonomous(unittest.TestCase):
    def test_unlocked(self):
        p = np.zeros((2, 3, 2, 4))
        p[1, 2, 0, 0] = 1.0
        for lock, expected in ((False, 2), (True, 0)):
            rule = r.Check(6, "memory", lock)
            self.assertEqual(rule(None, None, None, p, None, [1] * 6), expected)

    def test_run(self):
        seed = 288566001
        w, _ = r.f.develop(seed + 30000, 1)
        params = r.m.fit(seed + 50000, 1)
        result = r.run(
            seed,
            2,
            "switch",
            True,
            w,
            r.b.reader(seed + 40000, w, 1),
            r.lut.catalog(w),
            params,
        )
        self.assertEqual(result["scores"]["memory"], result["scores"]["direct"])
        self.assertEqual(len(result["window"]), 4)
