import unittest

import numpy as np
import rtm_repair_memodaydory_meadowgull as m


class Frozen(unittest.TestCase):
    def test_merge(self):
        rng = np.random.default_rng(112399001)
        w = rng.dirichlet(np.ones(6), 4)
        p = rng.dirichlet(np.ones(35), (6, 16))
        h = rng.uniform(0.1, 1.9, (16, 35))
        e, v = m.aggregate(w, p)
        np.testing.assert_allclose(
            e[:, None] + (1 - e[:, None]) * (v * h).sum(-1),
            w @ (m.LEVELS[:, None] + (1 - m.LEVELS[:, None]) * (p * h).sum(-1)),
        )

    def test_sample(self):
        rng = np.random.default_rng(112399002)
        net, rho = m.world.train(rng)
        k = m.f.kernel(rho)
        p, batches = m.stream(rng, net, k, m.world.links(rng), 1, 5, 0.2)
        q = np.broadcast_to(p, (6, 16, 35))
        s = m.grade(net, k, batches[0], np.eye(6), q)
        self.assertEqual(s.shape, (6, 12))
        self.assertEqual(s[0, -1], 0.0)
