import unittest
from random import Random

import rtm_repair_memodaydory_woodduck as t
import torch


class Query(unittest.TestCase):
    def test_hidden(self):
        g, _, net, w = t.r.init(43308991)
        data = t.make(g, Random(43308991), range(9), 2)
        self.assertTrue(torch.equal(data["f"][:, 0], data["f"][:, 2]))
        self.assertTrue(torch.equal(data["f"][:, 1], data["f"][:, 3]))
        weights = {
            "linear": [torch.ones(4, dtype=t.D)],
            "odd": [t.r.rand(g, 4, 8), w],
            "add": [t.r.rand(g, 4, 8), w],
        }
        p = t.assess(net, w, data, weights)
        self.assertEqual(p["arms"]["linear"]["after"], p["arms"]["posterior"]["after"])
        self.assertEqual(p["arms"]["posterior"]["echo"], 36)

    def test_margin(self):
        s = t.b.p.state([(0, 0), (1, 0), (2, 1)], 1)
        for r in range(2):
            for j in range(2):
                obs = (j, 1, r)
                for k in (0, 1):
                    self.assertAlmostEqual(
                        sum(t.feature(s, obs, k)),
                        t.b.p.margin(s, obs) * (1 - 2 * r * k) / sum(s),
                    )
