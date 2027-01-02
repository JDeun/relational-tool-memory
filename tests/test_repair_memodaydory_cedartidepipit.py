import unittest

import numpy as np
import rtm_repair_memodaydory_cedartidepipit as r


class Sharing(unittest.TestCase):
    def test_count(self):
        p = np.zeros((10, 3))
        p[:, 0] = 0.1
        self.assertEqual(len(set(r.split(p, "adaptive"))), 5)
        p[:2, 0] = 0.4
        self.assertEqual(len(set(r.split(p, "adaptive"))), 3)

    def test_compare(self):
        s = 278566001
        w, _ = r.f.develop(s + 30000, 1)
        model = r.b.reader(s + 40000, w, 1)
        ans = r.compare(
            s,
            6,
            "return",
            True,
            r.j.h.fit(s),
            w,
            model,
            {"memory": "adaptive", "dense": "dense", "pool": "pool", "low": "reverse"},
        )
        self.assertLessEqual(ans["cost"]["memory"][0], 120)
        self.assertEqual(ans["cost"]["dense"][0], 240)
