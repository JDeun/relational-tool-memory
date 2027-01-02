import unittest

import numpy as np
import rtm_repair_memodaydory_brownbunting as a


class Policy(unittest.TestCase):
    def test_chosen(self):
        rng = np.random.default_rng(115199001)
        _, _, base, _ = a.b.i.j.r.init(115199002)
        net, rho = a.g.train(rng)
        wires = a.g.links(rng)
        x, _ = a.g.l.extended(rng, a.b.c.drawsign(rng, (16, 4)), 8)
        D = a.b.vec(rng.normal(size=(x.shape[-1], 4)))
        head = a.b.vec(rng.normal(size=(x.shape[-1], 6)))
        system = base, head, D, net, rho, a.g.f.kernel(rho), wires
        tokens = a.layer.batch(system, rng, 22, 0.14)
        weights = rng.dirichlet(np.ones(35), 16)
        aux = a.fast.prepare(net)
        for fixed in (False, True):
            rows = {
                n: a.decide(system, tokens, weights, n, 0.16, fixed, aux)
                for n in a.ARMS
            }
            for x, y in zip(rows["memory"][:2], rows["external"][:2], strict=True):
                np.testing.assert_array_equal(x, y)
            if fixed:
                for j, _, _ in rows.values():
                    np.testing.assert_array_equal(j, tokens[2].j)
