import unittest

import numpy as np
import rtm_repair_memodaydory_cocoajay as d


class Interventions(unittest.TestCase):
    def test_order(self):
        rng = np.random.default_rng(105999002)
        _, _, base, _ = d.b.i.j.r.init(105999003)
        x, _ = d.fit.t.l.extended(rng, d.gen.c.drawsign(rng, (16, 4)), 8)
        net, rho = d.gen.train(rng)
        D = d.b.vec(rng.normal(size=(x.shape[-1], 4)))
        system = (base, D, D, net, rho, d.b.f.kernel(rho), d.gen.links(rng))
        params = {"pair": (0.5, 0.25), "key": (0.0, 1, 1.0)}
        params.update(tab=0.75, tree=1.0)
        rows = d.audit(system, rng, 2, 23, params)
        self.assertEqual([r[0] for r in rows], ["same", "weak", "weak", "return"])
        for _, scores, summary in rows:
            self.assertEqual(summary[0], summary[1])
            self.assertEqual(scores["memory"], scores["conflict"])
