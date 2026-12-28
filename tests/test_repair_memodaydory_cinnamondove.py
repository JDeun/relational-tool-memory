import unittest

import numpy as np
import rtm_repair_memodaydory_cinnamondove as d


class Decisions(unittest.TestCase):
    def test_choice(self):
        rng = np.random.default_rng(100599001)
        net, rho = d.fit.train(rng)
        v, obs = d.fit.draw(rng, 32, d.fit.links(rng), 4)
        e = d.fit.start(rng, v)
        weights = rng.dirichlet(np.ones(81), 32)
        tab = d.t.tables(d.b.f.kernel(rho), weights, obs)
        np.testing.assert_array_equal(
            d.choose(net, e, v, tab), d.b.actions(net, e, v, tab)
        )

    def test_order(self):
        rng = np.random.default_rng(100599002)
        _, _, base, _ = d.b.i.j.r.init(100599003)
        x, _ = d.t.l.extended(rng, d.c.drawsign(rng, (16, 4)), 8)
        net, rho = d.fit.train(rng)
        D = d.b.vec(rng.normal(size=(x.shape[-1], 4)))
        system = (base, D, D, net, rho, d.b.f.kernel(rho), d.fit.links(rng))
        params = {
            "memory": [1.0, 1.0, 0.7],
            "simple": [1.0, 0.5, 0.0],
            "tab": 0.75,
            "adapter": 1.0,
        }
        out = d.assess(system, rng, 2, 5, 6, params)
        self.assertEqual(out["scores"]["memory"], out["scores"]["external"])
        self.assertLess(out["error"], 1.0e-10)
