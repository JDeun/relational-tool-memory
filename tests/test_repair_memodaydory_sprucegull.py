import unittest

import numpy as np
import rtm_repair_memodaydory_sprucegull as m


class Cost(unittest.TestCase):
    def test_tree(self):
        rng = np.random.default_rng(97799001)
        tab = rng.dirichlet(np.ones(16))
        bits = m.b.f.S
        state, idx, _ = m.b.prev.write(tab, bits)
        np.testing.assert_allclose(m.tree(tab, bits), m.b.prev.restore(state, idx))

    def test_order(self):
        self.assertEqual(len(set(m.ARMS)), 5)
        with self.assertRaises(AssertionError):
            m.validate([], [])

    def test_reference(self):
        import torch

        rng = np.random.default_rng(97799002)
        _, _, base, _ = m.b.i.j.r.init(97799003)
        x, y = m.l.extended(rng, m.b.c.drawsign(rng, (10, 4)), 8)
        r = m.b.vec(rng.uniform(-0.8, 0.8, (4,)))
        ordinary = base.layer(x, 2)
        output, score = m.forward(base, x, y[:, :4], r, "internal")
        ref, check = m.forward(base, x, y[:, :4], r, "external")
        for u, v in ((output, ordinary), (ref, ordinary), (score, check)):
            torch.testing.assert_close(u, v, atol=1e-10, rtol=0)
