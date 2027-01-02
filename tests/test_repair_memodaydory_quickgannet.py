import unittest

import numpy as np
import rtm_repair_memodaydory_quickgannet as m


class Decode(unittest.TestCase):
    def test_same_weights(self):
        rng = np.random.default_rng(90399001)
        net, rho = m.e.train(rng)
        r, g, _ = m.e.ledger(rng, *m.f.links(rng)[:2])
        x, y = m.i.inputs(rng, g)
        k = m.f.kernel(rho)
        w = m.s.trust(net, k, r, g)
        np.testing.assert_array_equal(w, m.s.trust(net, k, r, y[:, :4].numpy()))
        np.testing.assert_array_equal(
            w, m.s.trust(net, k, r, x[:, -1, :4].sign().numpy())
        )
