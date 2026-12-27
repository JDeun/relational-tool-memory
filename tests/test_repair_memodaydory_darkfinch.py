import unittest
from random import Random

import rtm_repair_memodaydory_darkfinch as t
import torch


class Channel(unittest.TestCase):
    def test_route(self):
        for i in range(12):
            a, _, b = t.dictionary(Random(43709021 + i))
            self.assertEqual(a, b)

    def test_separate(self):
        g, _, model, _ = t.r.init(43709123)
        data = t.t.make(g, Random(43709123), range(9), 1)
        weight = model.w[t.d.M + "out_proj.weight"].clone()
        out = t.isolate(model, data, torch.ones(1, dtype=t.r.D))
        self.assertTrue(torch.equal(weight, model.w[t.d.M + "out_proj.weight"]))
        self.assertEqual(len(out), 2)
