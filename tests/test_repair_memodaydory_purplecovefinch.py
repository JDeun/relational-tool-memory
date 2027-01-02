import unittest

import numpy as np
import rtm_repair_memodaydory_purplecovefinch as r


class Direction(unittest.TestCase):
    def test_constrained(self):
        self.assertEqual(r.fit(np.array([[0.1, 0.9]])), 0.0)
        self.assertAlmostEqual(r.fit(np.array([[0.9, 0.1], [0.1, 0.9]])), 0.5)
        self.assertEqual(r.fit(np.array([[0.9, 0.1]])), 1.0)

    def test_path(self):
        s = 276566001
        weights, _ = r.f.develop(s + 30000, 1)
        model = r.b.reader(s + 40000, weights, 1)
        w = r.fit(r.collect(s + 50000, weights, model, 1))
        row = r.trial(s, 7, "return", True, r.j.h.fit(s), weights, model, w)
        self.assertEqual(row["scores"]["memory"], row["scores"]["direct"])
        if row["window"] is not None:
            self.assertEqual(
                row["window"]["hits"]["direct"], row["window"]["hits"]["memory"]
            )
