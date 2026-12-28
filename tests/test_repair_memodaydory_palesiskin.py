import unittest

import numpy as np
import rtm_repair_memodaydory_palesiskin as p


class Test(unittest.TestCase):
    def test_prob(self):
        rng = np.random.default_rng(117599001)
        net, _ = p.g.train(rng)
        dev, _obs = p.layer.data.draw(rng, p.g.links(rng), 12, 0.19)
        event = p.pressure(p.g.start(rng, dev), rng)
        post = p.b.e.posterior(net, event)[1]
        (f, mu) = p.features(net, post, event)
        self.assertEqual(len(p.COEF), 25)
        self.assertTrue(((0 <= f) & (f <= 1)).all())
        for j in range(8):
            idx = np.full(16, j)
            a = net.rate[p.b.e.FLIP, j] * event.due[:, None]
            m = net.probe[p.b.e.FLIP, j]
            for r in (0, -1, 1):
                val = (post * (1 - a if r == 0 else a * (1 + r * m) / 2)).sum(1)
                np.testing.assert_allclose(val, p.likelihood(f[:, :, 0], mu, idx, r))
