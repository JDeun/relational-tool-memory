import unittest

import numpy as np
import rtm_repair_memodaydory_rufousibis as a
import torch


class Write(unittest.TestCase):
    def test_frame(self):
        rng = np.random.default_rng(114799001)
        q, k = a.b.vec(rng.normal(size=(2, 16, 3)))
        k[0] = 0
        q[1] = 0
        k[2] = q[2]
        k[3] = q[3] = 0
        n, d, h = a.frame(q, k, a.b.vec(rng.random((16, 1))))
        self.assertLess(float(a.dot(n, k).abs().max()), 1e-11)
        self.assertLess(float(a.dot(h, q).abs().max()), 1e-11)
        torch.testing.assert_close(a.dot(n, d), torch.ones_like(q[:, :1]))

    def test_mask(self):
        codes = np.arange(256)
        np.testing.assert_array_equal(a.pack(a.unpack(codes)), codes)
        rng = np.random.default_rng(114799002)
        net, _rho = a.g.train(rng)
        dev, _obs = a.layer.data.draw(rng, a.g.links(rng), 22, 0.25)
        event = a.g.start(rng, dev)
        post = a.b.e.posterior(net, event)[1]
        code, ctx = a.plan(post, dev.task, net, event)
        ref = a.g.d0.util.contraction(post, dev.task, net, event, False)[0]
        np.testing.assert_allclose(a.finish(code, ctx), ref, atol=1.0e-12, rtol=0)
