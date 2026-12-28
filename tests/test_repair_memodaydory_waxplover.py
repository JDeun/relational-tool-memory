import unittest

import numpy as np
import rtm_repair_memodaydory_waxplover as d


class Fixed(unittest.TestCase):
    def test_control(self):
        rng = np.random.default_rng(112599001)
        _, _, base, _ = d.b.i.j.r.init(112599002)
        x, _ = d.g.l.extended(rng, d.c.drawsign(rng, (16, 4)), 8)
        net, rho = d.g.train(rng)
        dec = d.b.vec(rng.normal(size=(x.shape[-1], 4)))
        system = (base, dec, dec, net, rho, d.g.f.kernel(rho), d.g.links(rng))
        p, batches = d.m.stream(rng, net, system[5], system[6], 1, 2, 0.2)
        rows, _, _ = d.score(system, batches[0], 0.12, np.tile(p, (16, 1)), rng)
        np.testing.assert_array_equal(rows[0], rows[1])
