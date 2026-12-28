import unittest

import numpy as np
import rtm_repair_memodaydory_scarletgannet as m
import torch


class Suffix(unittest.TestCase):
    def test_rank(self):
        rng = np.random.default_rng(96799001)
        _, _, base, _ = m.b.i.j.r.init(96799002)
        x, _y = m.l.extended(rng, m.b.c.drawsign(rng, (8, 4)), 12)
        args, plain = m.layer_inputs(base, x)
        direction = m.unit(args)
        r = m.b.vec(rng.random(4))
        reads, _s, u, _a, _ = m.l.run(args, r, 0)
        torch.testing.assert_close(direction * r[..., None], u, atol=1e-13, rtol=0)
        torch.testing.assert_close(plain, m.replay(base, x, reads), atol=1e-12, rtol=0)
