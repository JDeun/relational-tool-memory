"""Small hand inputs for a reusable last-slot cache."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_cranse_cache import finish, prepare
    from rtm_repair_memodaydory_model import Dory, parallel, recurrent
    from rtm_repair_memodaydory_wake import fixture


@unittest.skipIf(torch is None, "requires torch")
class CranseCache(unittest.TestCase):
    def setUp(self):
        cfg, weights, _ = fixture(102, rows=1, length=1)
        self.net = Dory(cfg, weights)
        self.x = torch.arange(-40, 40, dtype=torch.float64).reshape(2, 5, 8) / 20
        self.a = self.x[:, 1].flip(-1)

    def test_revisions_replay_and_storage(self):
        cache = prepare(self.net, self.x.requires_grad_())
        self.assertEqual(cache.tail.shape, (2, 3, 48))
        self.assertEqual(cache.state.shape, (2, 4, 3, 2))
        for field in cache:
            self.assertFalse(field.requires_grad)
            self.assertEqual(field.untyped_storage().nbytes(), field.numel() * 8)
        saved = [field.clone() for field in cache]
        first = finish(self.net, cache, self.a)
        for slot in (-self.a, self.a, torch.zeros_like(self.a), self.a):
            answer = finish(self.net, cache, slot)
            for backend in (parallel, recurrent):
                net = Dory(self.net.c, self.net.w, backend)
                expected = net.layer(torch.cat((self.x, slot[:, None]), 1), 0)[:, -1]
                torch.testing.assert_close(answer, expected, rtol=0, atol=1e-9)
        self.assertTrue(torch.equal(first, finish(self.net, cache, self.a)))
        for original, current in zip(saved, cache, strict=True):
            self.assertTrue(torch.equal(original, current))

    def test_minimum_prefix_is_copied(self):
        prefix = self.x[:, :3]
        expected = self.net.layer(torch.cat((prefix, self.a[:, None]), 1), 0)[:, -1]
        cache = prepare(self.net, prefix)
        prefix.zero_()
        torch.testing.assert_close(
            finish(self.net, cache, self.a), expected, rtol=0, atol=1e-9
        )
        with self.assertRaises(ValueError):
            prepare(self.net, prefix[:, :2])
        with self.assertRaises(ValueError):
            finish(self.net, cache, self.a[:1])
