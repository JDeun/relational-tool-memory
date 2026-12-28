import unittest

import numpy as np
import rtm_repair_memodaydory_pearprion as d


class Interventions(unittest.TestCase):
    def test_order(self):
        rng = np.random.default_rng(107799002)
        _, _, base, _ = d.b.i.j.r.init(107799003)
        x, _ = d.gen.fit.t.l.extended(rng, d.gen.c.drawsign(rng, (16, 4)), 8)
        net, rho = d.gen.train(rng)
        D = d.b.vec(rng.normal(size=(x.shape[-1], 4)))
        system = (base, D, D, net, rho, d.b.f.kernel(rho), d.gen.links(rng))
        params = {"pair": (0.5, 0.25), "single": (0.8, 0.5)}
        params.update(mix=2)
        out = d.e.assess(system, rng, 2, 5, 6, params, d.ARMS, "memory", d.block)
        self.assertEqual(out["scores"]["memory"], out["scores"]["external"])
        self.assertLess(out["error"], 1.0e-10)

    def test_uniform(self):
        rng = np.random.default_rng(107799004)
        state = d.learn.reset(rng.random(35), 35)
        for p in d.learn.GRID:
            np.testing.assert_allclose(
                d.learn.shift(state, p), d.shift(state, p, d.CAND[0])
            )
            for w in d.CAND:
                self.assertAlmostEqual(d.shift(state, p, w).sum(), 1.0)
