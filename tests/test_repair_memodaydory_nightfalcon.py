import unittest

import rtm_repair_memodaydory_nightfalcon as v
import torch


class Symmetry(unittest.TestCase):
    def test_dedicated(self):
        g = torch.Generator().manual_seed(44507898)
        w = [v.r.rand(g, *size) for size in ((2, 4), (4,), (6, 8), (8,))]
        f = v.r.rand(g, 12, 4, 2)
        sign = torch.ones(12, dtype=v.D)
        a = v.score("dedicated", w, f, sign)
        b = v.score("dedicated", w, f[:, [0, 2, 3, 1]], -sign)
        torch.testing.assert_close(a, -b)
        self.assertEqual(sum(p.numel() for p in w), 68)

    def test_target(self):
        self.assertEqual(v.features(((0, 1), (2, 0), (1, 0), (0, 2)), 3)[0], (0, 2))
