import unittest

import numpy as np
import rtm_repair_memodaydory_quietwren as d


class Decisions(unittest.TestCase):
    def test_choice(self):
        rng = np.random.default_rng(110999001)
        net, rho = d.gen.train(rng)
        v, obs = d.gen.draw(rng, 32, d.gen.links(rng), 4)
        e = d.gen.start(rng, v)
        weights = rng.dirichlet(np.ones(35), 32) @ d.gen.P
        tab = d.fit.t.tables(d.b.f.kernel(rho), weights, obs)
        np.testing.assert_array_equal(
            d.choose(net, e, v, tab), d.b.actions(net, e, v, tab)
        )

    def test_order(self):
        rng = np.random.default_rng(110999002)
        _, _, base, _ = d.b.i.j.r.init(110999003)
        x, _ = d.fit.t.l.extended(rng, d.c.drawsign(rng, (16, 4)), 8)
        net, rho = d.gen.train(rng)
        D = d.b.vec(rng.normal(size=(x.shape[-1], 4)))
        system = (base, D, D, net, rho, d.b.f.kernel(rho), d.gen.links(rng))
        params = {"eps": 0.16, "pair": (0.5, 0.25), "single": (0.8, 0.5)}
        params.update(tab=0.75, tree=1.0)
        out = d.assess(system, rng, 2, 5, 6, params)
        self.assertEqual(out["scores"]["memory"], out["scores"]["external"])
        self.assertLess(out["error"], 1.0e-10)
