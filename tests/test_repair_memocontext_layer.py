import unittest

import numpy as np
import rtm_repair_memocontext_layer as p
import torch
from test_repair_memocenter_layer import Curve, example


class TestContext(unittest.TestCase):
    def test_sources(self):
        h = torch.arange(8 * 6, dtype=torch.float32).reshape(8, 6)
        zero, mean, other = p.sources(h, h.numpy())
        torch.testing.assert_close(mean, h.mean(0).expand_as(h))
        torch.testing.assert_close(zero, torch.zeros_like(h))
        torch.testing.assert_close(other[:4], h[4:])
        with self.assertRaises(ValueError):
            p.sources(h[1:], h.numpy())

    @torch.no_grad()
    def test_weights(self):
        rec, _, _ = example(16)
        net = p.Joint(8, 10, (3, 6))
        net.metric.weight.normal_()
        h = rec["h"]
        f = p.sources(h, h.numpy())
        x = torch.randn(16, 2, 10)
        t = torch.ones(16)
        y, _, e, _, c, z = p.paths(Curve(), rec, [net] * 3, f, x, t)
        torch.testing.assert_close(z[0], e[..., :3])
        torch.testing.assert_close(p.weights(net, f[0]), torch.ones(16, 10))
        self.assertEqual(c.shape, (3, 4, 16, 2))
        self.assertEqual(p.differences(net, h, f).shape, (3, 16, 2))
        out = p.paths(Curve(), rec, [net] * 3, (h, h, h), x, t)
        for v in out[-2]:
            torch.testing.assert_close(v, y[:4])
        np.testing.assert_array_equal(p.differences(net, h, (h, h, h)), 0)
