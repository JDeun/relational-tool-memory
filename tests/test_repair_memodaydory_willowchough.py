import unittest

import numpy as np
import rtm_repair_memodaydory_willowchough as v
import torch


class Symmetry(unittest.TestCase):
    def test_neg(self):
        r = np.random.default_rng(989280)
        w = v.c.draw(r, 16, 3)
        h = v.m.evidence(v.c.record(w))
        param = v.a.params()
        torch.testing.assert_close(v.teacher(param, h), -v.teacher(param, -h))
        x, y, _ = v.t.pack(h, w.task)
        base = v.f.backbone(v.f.core.v.b.init(989281)[0])
        p = v.t.init(r)
        for k in ("late", "linear_nn", "deep", "raw"):
            z = v.predict(base, x, y, p, k)
            self.assertEqual(tuple(z.shape), (64, 3))
            self.assertTrue(torch.equal(z, -v.predict(base, -x, -y, p, k)))
