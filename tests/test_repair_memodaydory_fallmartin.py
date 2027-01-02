import unittest

import rtm_repair_memodaydory_fallmartin as t
import torch


class Route(unittest.TestCase):
    def test_direct(self):
        for p in t.PERMS:
            self.assertEqual(t.assess(t.DIRECT, p, p, t.LAWS[0])[1:], [0.72, 1.5, 2.5])

    def test_forward(self):
        torch.set_num_threads(1)
        net = t.b.init(546)[0]
        x, key = t.contexts(net)
        m = [
            torch.zeros(shape, dtype=x.dtype)
            for shape in ((3, 8), (8, 6), (3, 8), (8, 3))
        ]
        for mode in ("base", "hidden", "output"):
            y = t.get_policy(net, x, key, mode, t.teach(net, x, mode, m))
            self.assertEqual(set(y), set(t.DIRECT))
