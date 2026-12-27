import unittest

import rtm_repair_memodaydory_palmwarbler as p
import torch


class Trace(unittest.TestCase):
    def test_roundtrip(self):
        seq, raw, *_ = p.draw(p.Random(44909244), 1)
        self.assertEqual(p.flip(p.flip(seq)), seq)
        self.assertEqual(
            [v[0] for row in seq for v in row], [x * r for _, x, r, _ in raw]
        )

    def test_bag(self):
        g = torch.Generator().manual_seed(44909189)
        theta = [p.r.rand(g, *a) for a in ((4, 8), (8, 8), (8,), (8,), (1,))]
        data = p.r.rand(g, 9, 4, 4)
        torch.testing.assert_close(
            p.read("bag", theta, data), p.read("bag", theta, data.flip(1))
        )
        self.assertEqual(sum(x.numel() for x in theta), 113)
