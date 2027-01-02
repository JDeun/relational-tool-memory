import unittest

import numpy as np
import rtm_repair_memodaydory_rustedowl as q
import torch


class Fork(unittest.TestCase):
    def test_prefix(self):
        net = q.r.r.init(82799001)[2]
        rng = np.random.default_rng(82799002)
        x, _ = q.core.v.c.general(rng, 7)
        state, old, at, base = q.shared(net, x)
        torch.testing.assert_close(
            q.core.v.b.forward(net, x), base, atol=1.0e-10, rtol=0
        )
        self.assertEqual((state[0].numel(), old[0].numel()), (24, 144))
        p = q.init(rng)
        self.assertEqual(sum(v.numel() for v in p), 96)
        u = q.vec(rng.random((7, 4)))
        pack = (state, old, at, base, u, u)
        torch.testing.assert_close(
            q.predict(net, pack, p, "branch"),
            q.predict(net, pack, p, "forward"),
            atol=1.0e-10,
            rtol=0,
        )
