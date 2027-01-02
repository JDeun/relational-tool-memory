import unittest

import numpy as np
import rtm_repair_memodaydory_redjacana as d


class Interventions(unittest.TestCase):
    def test_order(self):
        rng = np.random.default_rng(107599002)
        _, _, base, _ = d.b.i.j.r.init(107599003)
        x, _ = d.gen.fit.t.l.extended(rng, d.gen.c.drawsign(rng, (16, 4)), 8)
        net, rho = d.gen.train(rng)
        D = d.b.vec(rng.normal(size=(x.shape[-1], 4)))
        system = (base, D, D, net, rho, d.b.f.kernel(rho), d.gen.links(rng))
        params = {"pair": (0.5, 0.25), "single": (0.8, 0.5)}
        params.update(tab=0.75, tree=1.0)
        out = d.e.assess(system, rng, 2, 5, 6, params, d.ARMS, "memory", d.block)
        self.assertEqual(len(d.amend(system, rng, params, 12)), 5)
        self.assertEqual(out["scores"]["memory"], out["scores"]["external"])
        self.assertLess(out["error"], 1.0e-10)
