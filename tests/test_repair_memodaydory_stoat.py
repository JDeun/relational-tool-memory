import unittest
from types import SimpleNamespace

import rtm_repair_memodaydory_stoat as a
import torch


class Compact(unittest.TestCase):
    def test_strict(self):
        q = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        r = torch.arange(1.0, 6.0).repeat(6, 1)
        self.assertEqual(a.earliest(q, r).tolist(), [0, 1, 2, 4, 8, 16])
        with self.assertRaises(ValueError):
            a.earliest(q, r.flip(1))

    def test_blank(self):
        cache = object()
        end, words = a.advance(None, cache, torch.tensor([3]), 0, False)
        self.assertIs(cache, end)
        self.assertEqual(words, [])

    def test_final(self):
        cache = a.l.g.cache.Cache(torch.ones(2, 1), torch.zeros(2, 1, 2, 1))
        obj = SimpleNamespace(final=(cache,), op=2 * torch.eye(2).expand(2, 1, 2, 2))
        out = a.endpoint(obj, torch.tensor([1]), torch.ones_like(cache.state))
        self.assertEqual(out[0].state.flatten().tolist(), [2, 2])
        self.assertEqual(float(cache.state.sum()), 0.0)
