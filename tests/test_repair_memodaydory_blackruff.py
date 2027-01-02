import unittest

import numpy as np
import rtm_repair_memodaydory_blackruff as d


class Decisions(unittest.TestCase):
    def test_choice(self):
        rng = np.random.default_rng(102399001)
        net, rho = d.gen.train(rng)
        v, obs = d.gen.draw(rng, 32, d.gen.links(rng), 4)
        e = d.gen.start(rng, v)
        weights = rng.dirichlet(np.ones(22), 32) @ d.gen.P
        tab = d.fit.t.tables(d.b.f.kernel(rho), weights, obs)
        np.testing.assert_array_equal(
            d.choose(net, e, v, tab), d.b.actions(net, e, v, tab)
        )

    def test_order(self):
        rng = np.random.default_rng(102399002)
        _, _, base, _ = d.b.i.j.r.init(102399003)
        x, _ = d.fit.t.l.extended(rng, d.c.drawsign(rng, (16, 4)), 8)
        net, rho = d.gen.train(rng)
        D = d.b.vec(rng.normal(size=(x.shape[-1], 4)))
        system = (base, D, D, net, rho, d.b.f.kernel(rho), d.gen.links(rng))
        params = {
            k: [[1.0, 0.7]] * 3 for k in ("memory", "full", "small", "pool", "fixed")
        }
        params.update(tab=0.75, tree=1.0)
        out = d.assess(system, rng, 2, 5, 6, params)
        self.assertEqual(out["scores"]["memory"], out["scores"]["external"])
        self.assertLess(out["error"], 1.0e-10)
