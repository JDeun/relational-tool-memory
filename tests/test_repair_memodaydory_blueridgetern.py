import unittest

import numpy as np
import rtm_repair_memodaydory_blueridgetern as r


class Allocate(unittest.TestCase):
    def test_limits(self):
        p = np.full((10, 3), 1 / 30)
        for theta in (0, 2):
            b = r.Budget("memory", (theta, 0), ())
            self.assertEqual(sum(b(p, np.arange(10)) for _ in range(24)), 72)
            self.assertEqual(b.spent, 12)

    def test_live(self):
        seed = 278766001
        w, _ = r.r.f.develop(seed + 30000, 1)
        m = r.r.b.reader(seed + 40000, w, 1)
        cut = r.calibration(seed + 50000, w, m, 1)
        ans = r.trial(seed, 5, "switch", True, r.r.j.h.fit(seed), w, m, cut)
        self.assertEqual(ans["cost"]["memory"][0], 96)
        self.assertLessEqual(ans["repair"][4], ans["repair"][1])
