import unittest

import numpy as np
import rtm_repair_memodaydory_marshkite as t
import torch


class Mixer(unittest.TestCase):
    def test_exact(self):
        rng = np.random.default_rng(989227)
        base = t.f.backbone(t.f.core.v.b.init(989226)[0])
        p = t.init(rng)
        w = t.c.draw(rng, 16)
        x, y, q = t.pack(t.m.evidence(t.c.record(w)), w.task)
        for k in t.WRITES:
            h = t.hidden(base, x, y, p, k)
            self.assertTrue(torch.equal(h, t.hidden(base, x, y, p, k, True)))
            t1 = t.scalar(h, p, q)
            self.assertTrue(torch.equal(t1, -t.scalar(-h, p, q)))
            self.assertEqual(tuple(t1.shape), (64,))
