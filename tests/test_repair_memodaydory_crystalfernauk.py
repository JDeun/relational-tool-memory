import unittest

import numpy as np
import rtm_repair_memodaydory_crystalfernauk as r


class Pair(unittest.TestCase):
    def test_gap(self):
        self.assertAlmostEqual(r.gap(np.array([0.2, 0.4])), 0.2)

    def test_compare(self):
        seed = 278166001
        weights, _ = r.f.develop(seed + 30000, 1)
        model = r.b.reader(seed + 40000, weights, 1)
        answer = r.compare(seed, 3, "return", True, r.j.h.fit(seed), weights, model)
        self.assertEqual(answer["scores"]["memory"], answer["scores"]["default_reader"])
        self.assertLess(answer["window"]["error"], 1.0e-10)
