import unittest
from itertools import permutations

import numpy as np
import rtm_repair_memodaydory_maplerivergull as c


class Certificate(unittest.TestCase):
    def test_all(self):
        for cells in permutations(range(6), 4):
            groups = c.grouped(np.array(cells))
            self.assertEqual(len(set(groups)), 14)
            self.assertEqual(len(groups), 20)

    def test_transfer(self):
        s = 272566001
        weights, _ = c.f.develop(s + 30000, 1)
        model = c.b.train(c.d.calibrate(s + 40000, weights, 1)), c.build(weights)
        self.assertEqual(model[1].nbytes, 7168)
        report = c.trial(s, 3, "switch", True, c.j.h.fit(s), weights, model)
        self.assertEqual(report["scores"]["memory"], report["scores"]["uncut"])
        self.assertTrue(24 <= report["reads"][0] <= report["reads"][1] <= 24 * 14)
