import unittest

import numpy as np
import rtm_repair_memodaydory_fireplover as a
import torch


class Internal(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(93199001)
        _, _, self.net, _ = a.i.j.r.init(93199002)
        self.x, self.y = a.i.j.queries(self.rng, 16)

    def test_expand(self):
        A = a.vec(self.rng.normal(size=(4, 8)))
        u = self.y[:, :4]
        z, mask, _ = a.activation(self.net, self.x, u, A, "inside")
        torch.testing.assert_close(
            z, a.expand(self.net, self.x, u, A), atol=1e-12, rtol=0
        )
        base, j, _ = a.activation(self.net, self.x, u * 0, A, "inside")
        self.assertTrue(torch.equal(base, self.net.layer(self.x, 1)))
        self.assertTrue(torch.equal(base[:, :-1], z[:, :-1]))
        self.assertTrue((mask != j).any())

    def test_joint(self):
        lk = self.y[:, :4].numpy()
        weights = a.h.unit(np.arange(1.0, 82.0))
        k = a.f.kernel(0.71)
        np.testing.assert_allclose(
            a.s.table(k, weights)[15 ^ a.f.index(lk)[:, None] ^ np.arange(16)],
            k[a.f.index(lk)] @ weights,
        )
        np.testing.assert_allclose(a.probs(0.3 * lk).sum(1), np.ones(len(lk)))

    def test_budget(self):
        d, _, r = a.future(self.rng, a.links(self.rng), 0, 24)
        with self.assertRaises(AssertionError):
            a.execute(d, r, r.i)
