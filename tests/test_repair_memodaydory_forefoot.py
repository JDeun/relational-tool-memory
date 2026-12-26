import unittest

import rtm_repair_memodaydory_forefoot as f
import torch


class ForefootTests(unittest.TestCase):
    def test_order(self):
        order = list(f.schedule())
        self.assertEqual(len(set(order)), 18)
        self.assertEqual([m for i, m in order[::6]], ["dense", "bound", "direct"])

    def test_routing(self):
        original = f.cache.prepare
        with f.route("streamBound") as tag:
            self.assertEqual(tag, "bound")
            self.assertIs(f.cache.prepare, f.stream)
        self.assertIs(f.cache.prepare, original)
        with self.assertRaises(ValueError), f.route("typo"):
            pass

    def test_matrix(self):
        torch.set_num_threads(1)
        cfg, w, _ = f.b.cw.fixture(11111)
        net = f.b.cw.Dory(cfg, w, f.b.cw.recurrent)
        x = torch.arange(6 * 20 * 8, dtype=torch.float64).reshape(6, 20, 8).sin()
        for length in (3, 4, 9, 19):
            prefix = x[:, :length]
            a = f.stream(net, prefix)
            z = f.cache.prepare(net, prefix)
            self.assertLessEqual(f.b.compare(a.tail, z.tail), 1e-10)
            self.assertLessEqual(f.b.compare(a.state, z.state), 1e-10)
            ref = net.layer(x[:, : length + 1], 0)[:, -1]
            self.assertLessEqual(
                f.b.compare(f.cache.finish(net, a, x[:, length]), ref), 1e-10
            )
        with self.assertRaises(ValueError):
            f.stream(net, x[:, :2])
