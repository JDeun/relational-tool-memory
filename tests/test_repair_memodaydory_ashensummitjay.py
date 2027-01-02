import unittest

import numpy as np
import rtm_repair_memodaydory_ashensummitjay as r


class Learned(unittest.TestCase):
    def test_fixed(self):
        x = np.zeros(12)
        coef = r.fit([(x, np.zeros(3), i) for i in (0, 1)])
        self.assertEqual(r.choose({"x": x, "values": [0.3, 0.35]}, coef)["main"], 1)

    def test_develop(self):
        s = 278366001
        w, _ = r.c.f.develop(s + 30000, 1)
        m = r.c.b.reader(s + 40000, w, 1)
        train = r.develop(s + 50000, w, m, 1)
        self.assertEqual(len(train), 8)
        self.assertEqual(r.fit(train)[0].shape, (12, 3))
