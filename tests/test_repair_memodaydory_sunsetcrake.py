import unittest

import numpy as np
import rtm_repair_memodaydory_sunsetcrake as a


class Both(unittest.TestCase):
    def test_marginal(self):
        rng = np.random.default_rng(113399001)
        g = a.gen
        net, rho = g.train(rng)
        dev, obs = a.layer.data.draw(rng, g.links(rng), 3, 0.21)
        event = g.start(rng, dev)
        p = rng.dirichlet(np.ones(35), 16)
        v = g.signed(p, rho, obs)
        t, L = a.layer.normalized(net, event, v, 0.21)
        rec = g.z.execute(dev, event, event.j)
        np.testing.assert_allclose(
            a.b.decode(net, rec, a.layer.mix(t, L)),
            a.b.decode(net, rec, 0.21 / 16 + 0.79 * a.route.full(v) / 16),
            atol=1e-12,
        )
        self.assertEqual(len(set(a.ARMS)), 12)
