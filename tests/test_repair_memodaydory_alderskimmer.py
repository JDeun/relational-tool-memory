import unittest

import numpy as np
import rtm_repair_memodaydory_alderskimmer as r


class Scratch(unittest.TestCase):
    def test_payload(self):
        rng = np.random.default_rng(111799001)
        args, _ = r.m.f.draw(111799002)
        net, rho = r.gen.train(rng)
        dev, obs = r.gen.draw(rng, 64, r.gen.links(rng), 4)
        e = r.gen.start(rng, dev)
        a = r.gen.signed(rng.dirichlet(np.ones(35), 64), rho, obs)
        state = r.route.unroll(r.m.f.prefix(args)[0], args, 7)
        y, mem = r.inject(state, args, a, net, e, 0.24)
        self.assertEqual(mem.untyped_storage().nbytes(), 96 * 64)
        self.assertLess(
            float(abs(state - r.restore(y, args[0][:, 7], mem)).max()), 1.0e-11
        )
        np.testing.assert_array_equal(
            r.route.recover(y, args)[0], r.route.external(net, e, a, args, 0.24)[0]
        )
