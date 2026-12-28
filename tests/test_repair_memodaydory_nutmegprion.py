import unittest

import numpy as np
import rtm_repair_memodaydory_nutmegprion as t
import torch


class Bound(unittest.TestCase):
    def test_exact(self):
        net = t.f.core.v.b.init(965306)[0]
        base = t.f.backbone(net)
        rng = np.random.default_rng(965307)
        x = t.f.vec(rng.normal(size=(4, 5)))
        p = [t.f.vec(rng.normal(size=k)) for k in ((3, 8), (2, 8), (8, 1))]
        c = {k: t.coefficient(base, x, p, k) for k in (*t.MODES, "output", "expand")}
        self.assertTrue(torch.equal(c["late"], c["expand"]))
        self.assertTrue(torch.allclose(c["output"], c["linear"]))
        for v in c.values():
            self.assertLessEqual(float(v.abs().max()), 1.0)
