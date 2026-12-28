import unittest

import numpy as np
import rtm_repair_memodaydory_silverwagtail as s


class Packing(unittest.TestCase):
    def test_equiv(self):
        rng = np.random.default_rng(113599001)
        net, rho = s.g.train(rng)
        dev, obs = s.gate.data.draw(rng, s.g.links(rng), 22, 0.21)
        event = s.g.start(rng, dev)
        a = s.g.signed(rng.dirichlet(np.ones(35), 16), rho, obs)
        q = s.b.vec(rng.normal(size=(16, 4, 3)))
        live = s.b.vec(rng.normal(size=(16, 4, 3, 2)))
        for e in (0, 0.16, 1):
            t, aux = s.pack(net, event, a, e)
            s.gate.replace(live, q, s.b.vec(t))
            np.testing.assert_array_equal(
                s.recover(live, q, aux),
                s.gate.mix(*s.gate.normalized(net, event, a, e)),
            )
