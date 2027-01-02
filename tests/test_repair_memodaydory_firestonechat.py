import unittest

import numpy as np
import rtm_repair_memodaydory_firestonechat as m
import torch


class Project(unittest.TestCase):
    def test_zero(self):
        x = torch.ones(1, 4, 3, 2, dtype=torch.float64)
        self.assertTrue(torch.equal(x, m.null(x, x[..., 0] * 0)))

    def test_causal(self):
        rng = np.random.default_rng(96199001)
        _, _, base, _ = m.b.i.j.r.init(96199002)
        x, _y = m.b.i.j.queries(rng, 24)
        p = m.w.capture(base, x)
        r = m.b.vec(rng.uniform(-1, 1, size=(4,)))
        start = m.early(p, m.w.write(p, r))
        x[:, 3] = -x[:, 3]
        later = m.w.capture(base, x)
        self.assertTrue(torch.equal(start, m.early(later, m.w.write(later, r))))
        n = m.w.tail(p, p.normal)[0]
        after = m.late(p, start, n)[0]
        torch.testing.assert_close(
            after - n, m.projected(p) * r[..., None, None], atol=1e-12, rtol=0
        )
