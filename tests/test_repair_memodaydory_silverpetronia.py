import unittest

import numpy as np
import rtm_repair_memodaydory_silverpetronia as t
import torch


class Arrival(unittest.TestCase):
    def test_baselines(self):
        rng = np.random.default_rng(98799001)
        k = t.f.kernel(0.72)
        w = rng.dirichlet(np.ones(81), 16)
        cues = t.b.c.drawsign(rng, (16, 4))
        full = t.tables(k, w, cues)
        tree = t.tree(w @ k[15].T, cues)
        for i in range(16):
            p = t.b.s.table(k, w[i])
            np.testing.assert_allclose(
                full[i], p[15 ^ t.f.index(cues)[i] ^ np.arange(16)], atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(
                tree[i], t.z.cost.tree(p, cues[i : i + 1])[0], atol=1e-12, rtol=0
            )

    def test_timing(self):
        rng = np.random.default_rng(98799002)
        net, rho = t.train(rng)
        k = t.f.kernel(rho)
        wires = t.links(rng)
        v, obs = t.draw(rng, 16, wires, 0)
        event = t.start(rng, v)
        p = rng.dirichlet(np.ones(81))
        anchor = t.g.reset(p)

        def prior(g):
            return t.priors("early", p, p, t.b.e.likelihood(net, k, event, g), anchor)

        pre = prior(obs)
        obs[6:] *= -1
        np.testing.assert_array_equal(pre[:7], prior(obs)[:7])
        self.assertTrue(np.all(event.z == t.c.CANCEL))

    def test_batch(self):
        rng = np.random.default_rng(98799003)
        _, _, base, _ = t.b.i.j.r.init(98799004)
        x, _y = t.l.extended(rng, t.c.drawsign(rng, (16, 4)), 8)
        args, plain = t.a.layer_inputs(base, x)
        r = t.b.vec(rng.uniform(-0.8, 0.8, (16, 4)))
        one = t.late.relay(args, r, 0.25)
        exact = t.late.relay(args, r, 0.25, "external")
        torch.testing.assert_close(
            plain, t.a.replay(base, x, one[0]), rtol=0, atol=1e-10
        )
        torch.testing.assert_close(one[2], exact[2], rtol=0, atol=1e-10)
