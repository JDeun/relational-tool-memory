import unittest

import numpy as np
import rtm_repair_memodaydory_dawnoriole as m
import torch


class Storage(unittest.TestCase):
    def test_transport(self):
        rng = np.random.default_rng(95199001)
        _, _, base, _ = m.b.i.j.r.init(95199002)
        x, _y = m.b.i.j.queries(rng, 24)
        p = m.w.capture(base, x)
        r = m.b.vec(rng.uniform(-1, 1, size=(4,)))
        for k, d, v in m.variations(p, r):
            torch.testing.assert_close(m.transport(p, d), v, atol=1e-12, rtol=0)
        for k, d, v in m.variations(p, r * 0):
            self.assertFalse(bool(v.any()))
