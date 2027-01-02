import unittest

import numpy as np
import rtm_repair_memodaydory_pearltern as d


class Interventions(unittest.TestCase):
    def test_order(self):
        rng = np.random.default_rng(106199002)
        _, _, base, _ = d.b.i.j.r.init(106199003)
        x, _ = d.fit.t.l.extended(rng, d.e.gen.c.drawsign(rng, (16, 4)), 8)
        net, rho = d.e.gen.train(rng)
        D = d.b.vec(rng.normal(size=(x.shape[-1], 4)))
        system = (base, D, D, net, rho, d.b.f.kernel(rho), d.e.gen.links(rng))
        params = {"pair": (0.5, 0.25), "key": (0.0, 1, 1.0)}
        params.update(tab=0.75, tree=1.0)
        out = d.e.assess(system, rng, 2, 5, 6, params, d.ARMS, "memory", d.block)
        self.assertEqual(out["scores"]["memory"], out["scores"]["external"])
        self.assertLess(out["error"], 1.0e-10)
