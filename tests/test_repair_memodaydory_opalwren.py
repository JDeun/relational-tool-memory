import unittest

import numpy as np
import rtm_repair_memodaydory_opalwren as d


class Stream(unittest.TestCase):
    def test_prefix(self):
        rng = np.random.default_rng(102599001)
        p = rng.dirichlet(np.ones(22))
        q = d.learn.anchor(p)
        x, after = d.stream(p, np.ones((16, 22)), q)
        np.testing.assert_allclose(after, 0.75 * p + 0.25 * q)
        np.testing.assert_allclose(x.sum(1), 1.0)

    def test_order(self):
        rng = np.random.default_rng(102599002)
        _, _, base, _ = d.b.i.j.r.init(102599003)
        x, _ = d.fit.t.l.extended(rng, d.gen.c.drawsign(rng, (16, 4)), 8)
        net, rho = d.gen.train(rng)
        D = d.b.vec(rng.normal(size=(x.shape[-1], 4)))
        system = (base, D, D, net, rho, d.b.f.kernel(rho), d.gen.links(rng))
        params = {
            k: [[1.0, 0.7]] * 3 for k in ("memory", "full", "small", "pool", "fixed")
        }
        params.update(tab=0.75, tree=1.0)
        out = d.e.assess(system, rng, 2, 5, 6, params, d.ARMS, "memory", d.block)
        self.assertEqual(len(d.amend(system, rng, params, 20)), 2)
        self.assertEqual(out["scores"]["memory"], out["scores"]["external"])
        self.assertLess(out["error"], 1.0e-10)
