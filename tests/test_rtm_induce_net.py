import unittest

import torch
from rtm_induce_net import D, W, batch, features, init, outside


class NetTests(unittest.TestCase):
    def test_edges(self):
        for x in ((), (1,), (-3, 2, 3)):
            self.assertEqual(len(features(x, (3, 1), ())), D)

    def test_masks(self):
        a = next(batch(120, 1, 32))
        b = next(batch(120, 1, 32))
        x, flag, labels = a
        for u, v in zip(a, b, strict=True):
            self.assertTrue(torch.equal(u, v))
        self.assertEqual(x.shape, (32, 3, 4, D))
        self.assertEqual(x[(flag == 0).squeeze(1), :, 3].abs().sum(), 0)
        self.assertEqual(labels.shape, (32, 3))

    def test_external_and_removal(self):
        net, _ = init(301)
        f = torch.randn(4, 4, D)
        h = torch.randn(4, 4, W)
        flag = torch.ones(4, 1)
        v = net(f, h, flag, 1, "memory")
        u = outside(dict(net.named_parameters()), f, h, flag, 1)
        for a, b in zip(v, u, strict=True):
            self.assertTrue(torch.equal(a, b))
        no = net(f, h, flag, 1, "reset")
        cleared = net(f, h * 0, flag, 1, "memory")
        self.assertTrue(torch.equal(no[0], cleared[0]))
        self.assertFalse(torch.equal(v[0], no[0]))

    def test_invariant_to_history_order(self):
        net, _ = init(303)
        f = torch.randn(4, 4, D)
        h = torch.randn(4, 4, W)
        flag = torch.ones(4, 1)
        v = net(f, h, flag, 1, "memory")
        ix = [2, 0, 1, 3]
        u = net(f[:, ix], h[:, ix], flag, 1, "memory")
        torch.testing.assert_close(v[0], u[0])
