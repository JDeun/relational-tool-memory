import unittest

import numpy as np
import rtm_repair_memodaydory_mistyfirwren as r


class Cert(unittest.TestCase):
    def test_tie(self):
        self.assertFalse(r.confident(np.array([0.0, 0.3, 0.5, 0.0]), 0.2))
        self.assertTrue(r.confident(np.array([0.0, 0.3, 0.51, 0.0]), 0.2))

    def test_actual(self):
        s = 280166001
        w, _ = r.f.develop(s + 30000, 1)
        m = r.b.reader(s + 40000, w, 1)
        v = r.trial(s, 4, "return", True, r.j.h.fit(s), w, m)
        self.assertEqual(len(v["ops"][0]), 24)
        self.assertEqual(v["scores"]["memory"], v["scores"]["direct"])
