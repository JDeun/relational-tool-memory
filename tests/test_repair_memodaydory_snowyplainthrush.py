import unittest

import numpy as np
import rtm_repair_memodaydory_snowyplainthrush as p


class Marginal(unittest.TestCase):
    def test_collision(self):
        def links(group, cells):
            return [int(cell in group) for cell in cells]

        for cells, same in [([1, 2, 3, 4], True), ([1, 2, 3, 5], False)]:
            self.assertEqual(links({1, 2, 5}, cells) == links({1, 2, 6}, cells), same)

    def test_stream(self):
        seed = 274566001
        weights, _ = p.f.develop(seed + 30000, 1)
        model = p.b.reader(seed + 40000, weights, 1)
        params = p.j.h.fit(seed)
        _, pair, _ = p.start(params, 0)
        self.assertTrue(np.allclose(p.expand(pair), p.j.prepare(params, 0)[1]))
        report = p.trial(seed, 6, "again", True, params, weights, model)
        self.assertEqual(report["scores"]["memory"], report["scores"]["direct"])
