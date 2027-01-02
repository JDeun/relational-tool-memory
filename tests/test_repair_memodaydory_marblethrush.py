import unittest

import numpy as np
import rtm_repair_memodaydory_marblethrush as m
import torch

b = m.b


class Means(unittest.TestCase):
    def test_compress(self):
        rng = np.random.default_rng(94199001)
        net, _ = b.train(rng)
        dev, _, r = b.future(rng, b.links(rng), 2, 16)
        log = b.execute(dev, r, r.j)
        z = rng.uniform(-0.9, 0.9, size=(16, 4))
        expected = b.c.take(b.decode(net, log, b.probs(z)), dev.task)
        x = b.vec(z).requires_grad_()
        y = m.likelihood(x, *m.compress(net, dev, log))
        np.testing.assert_allclose(y.detach().numpy(), expected, atol=1.0e-12, rtol=0)
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(float(x.grad.abs().sum()), 0.0)
