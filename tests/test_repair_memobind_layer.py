import unittest

import rtm_repair_memobind_layer as layer
import torch
from torch.nn.functional import normalize


class BoundTest(unittest.TestCase):
    def test_cosine_identity(self):
        x = normalize(torch.randn(4, 25, dtype=torch.float64))
        y = normalize(torch.randn_like(x))
        q = normalize(torch.randn(4, 2, 25, dtype=x.dtype), dim=-1)
        loc, pool = layer.distances(x, y, q)
        torch.testing.assert_close(pool.sum(1), ((x + y) * (q[:, 0] - q[:, 1])).sum(1))
        rev = layer.distances(x, y, q.flip(1))
        torch.testing.assert_close(-layer.mix(loc, pool), layer.mix(*rev))
        sole = layer.distances(None, y, q)
        torch.testing.assert_close(*sole)
        with self.assertRaises(ValueError):
            layer.distances(x, y, q[:1])

    def test_positive_and_antisymmetric(self):
        net = layer.Bounded(7, 17)
        h = torch.randn(9, 7)
        d = torch.randn(9, 17)
        self.assertTrue((net.diagonal(h) == 1).all())
        with torch.no_grad():
            net.metric.weight.normal_(std=20)
        self.assertTrue(((net.diagonal(h) >= 0.75) & (net.diagonal(h) <= 1.25)).all())
        edit, score = net(h, d)
        opp, reverse = net(h, -d)
        torch.testing.assert_close(edit, -opp)
        torch.testing.assert_close(score, -reverse)
        with self.assertRaises(ValueError):
            net(h, d[:, 1:])

    def test_revise(self):
        old, new = torch.randn(2, 5, 7)
        q = torch.randn(5, 2, 7)
        before = layer.mix(*layer.distances(old, new, q))
        changed = layer.mix(*layer.distances(-old, new, q))
        restored = layer.mix(*layer.distances(old, new, q))
        self.assertFalse(torch.equal(before, changed))
        self.assertTrue(torch.equal(before, restored))
