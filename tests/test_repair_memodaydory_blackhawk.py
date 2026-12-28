import unittest

import numpy as np
import rtm_repair_memodaydory_blackhawk as r


class Circuit(unittest.TestCase):
    def test_equal(self):
        rng = np.random.default_rng(110799001)
        args, _ = r.m.f.draw(110799002)
        net, rho = r.gen.train(rng)
        dev, obs = r.gen.draw(rng, 64, r.gen.links(rng), 26)
        event = r.gen.start(rng, dev)
        a = r.gen.signed(rng.dirichlet(np.ones(35), 64), rho, obs)
        general, live, key = r.circuit(args, a, net, event, 0.16)
        clean, _, other = r.circuit(args, a, net, event, 0.16, mode="flip")
        np.testing.assert_allclose(general.numpy(), clean.numpy(), atol=1.0e-11)
        self.assertGreater(float(abs(key - other).max()), 1.0e-6)
        np.testing.assert_array_equal(
            r.recover(live, args)[0], r.external(net, event, a, args, 0.16)[0]
        )

    def test_zero(self):
        args, _ = r.m.f.draw(110799003)
        _, e, n = r.frame(args[0][:, 7] * 0)
        np.testing.assert_allclose(r.payload(e[..., None], n).numpy(), 0.0, atol=1e-14)
