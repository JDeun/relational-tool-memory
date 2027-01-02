import unittest

import numpy as np
import rtm_repair_memodaydory_fernshoaljay as r


class SingleAction(unittest.TestCase):
    def test_orientation(self):
        x = np.ones(8)
        coef = r.fit([(x, 0, np.zeros((3, 3))), (x, 1, np.ones((3, 3)))])
        self.assertEqual(r.choose(x, 0, coef)["main"], 1)

    def test_pair(self):
        s = 276366001
        weights, _ = r.f.develop(s + 30000, 1)
        model = r.b.reader(s + 40000, weights, 1)
        coeff = r.fit(r.develop(s + 50000, weights, model, 1))
        row = r.compare(s, 7, "return", True, r.j.h.fit(s), weights, model, coeff)
        self.assertEqual(row["scores"]["memory"], row["scores"]["direct"])
        if row["window"] is not None:
            self.assertEqual(len(row["window"]["leads"]), 3)
