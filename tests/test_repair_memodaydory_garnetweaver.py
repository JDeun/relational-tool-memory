import unittest

import numpy as np
import rtm_repair_memodaydory_garnetweaver as r


class Calibration(unittest.TestCase):
    def test_conditions(self):
        rng = np.random.default_rng(103799001)
        _, _, base, _ = r.b.i.j.r.init(103799002)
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
        data = r.work(system, rng, [(14, 20), (2, 0)], r.rates.FIX)
        params = r.grid(data, r.rates.FIX)
        row = r.score(system, data, params)
        self.assertAlmostEqual(row["test"]["memory"], row["test"]["external"])
        self.assertIn(params["key"], r.GRID)
        u, v = r.trainsets(rng)
        self.assertEqual(len(set(u + v + list(r.gen.PATHS))), 60)
