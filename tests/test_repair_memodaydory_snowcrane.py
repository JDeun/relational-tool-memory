import unittest

import numpy as np
import rtm_repair_memodaydory_snowcrane as r


class Circuit(unittest.TestCase):
    def test_equal(self):
        rng = np.random.default_rng(111599001)
        args, _ = r.m.f.draw(111599002)
        net, rho = r.gen.train(rng)
        dev, obs = r.gen.draw(rng, 64, r.gen.links(rng), 26)
        event = r.gen.start(rng, dev)
        a = r.gen.signed(rng.dirichlet(np.ones(35), 64), rho, obs)
        general, live, _key = r.circuit(args, a, net, event, 0.16)
        clean, other, _ = r.base.circuit(args, a, net, event, 0.16)
        np.testing.assert_allclose(general.numpy(), clean.numpy(), atol=1.0e-11)
        np.testing.assert_allclose(live.numpy(), other.numpy(), atol=1e-12)
        np.testing.assert_array_equal(
            r.base.recover(live, args)[0], r.base.external(net, event, a, args, 0.16)[0]
        )

    def test_edges(self):
        rng = np.random.default_rng(111599003)
        p = rng.dirichlet(np.ones(35))
        l = rng.uniform(0.02, 0.11, (64, 35))
        for pair in [(0, 0.5), (0.5, 0), (0.5, 0.5), (0.5, 1)]:
            self.assertLess(r.checkfilter(p, l, pair, 0.08), 1.0e-10)
        with self.assertRaises(ValueError):
            r.scan(p, l, (0.5, 0.5), 0.08)
