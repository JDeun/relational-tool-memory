import unittest

import numpy as np
import rtm_repair_memodaydory_tealrail as r


class Calibration(unittest.TestCase):
    def test_conditions(self):
        rng = np.random.default_rng(102199001)
        _, _, base, _ = r.b.i.j.r.init(102199002)
        net, rho = r.gen.train(rng)
        width = r.fit.l.extended(rng, r.gen.c.drawsign(rng, (1, 4)), 8)[0].shape[-1]
        system = (
            base,
            r.b.vec(rng.normal(size=(width, 6))),
            r.b.vec(rng.normal(size=(width, 4))),
            net,
            rho,
            r.gen.f.kernel(rho),
            r.gen.links(rng),
        )
        data = r.work(system, rng, [(14, 20), (2, 0)])
        params = r.grid(data)
        scores, err = r.assess(system, data, params)
        self.assertLess(err, 1.0e-10)
        self.assertAlmostEqual(scores["memory"], scores["external"])
        self.assertEqual(len(params["full"]), 3)
        self.assertAlmostEqual(r.anchor(rng.dirichlet(np.ones(22))).sum(), 1)
