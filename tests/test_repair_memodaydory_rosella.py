import unittest

import rtm_repair_memodaydory_rosella as r
import torch
from rtm_repair_memodaydory_rosella import c


class Bounds(unittest.TestCase):
    def test_orthogonal(self):
        up = torch.eye(8, dtype=c.g.D)[:2]
        alpha = up.new_ones(2)
        t = r.w.Terms(
            up.new_zeros(9),
            up,
            alpha,
            alpha * 0,
            alpha.new_tensor([16, 8]),
            alpha.sum(),
        )
        self.assertEqual(r.spectral(t).upper.tolist(), [8, 8])

    def test_interval(self):
        net = c.g.Dory(*c.g.fixture(7103191, 1, 2)[:2], c.g.recurrent)
        ridge = torch.arange(9, dtype=c.g.D) / 100
        terms = r.spectral(r.w.prepare(net, ridge))
        d = torch.eye(8, dtype=c.g.D)[0]
        x = torch.eye(8, dtype=c.g.D)
        score = torch.arange(-4, 4, dtype=c.g.D) / 5
        source = score * 0.6
        lo, hi = r.interval(net, d, terms, x, score, source)
        for sign in (-1, 1):
            key = c.g.P
            h = x + sign * net.w[key + "norm.weight"] @ net.w[key + "out_proj.weight"].T
            h[:, 0] = 2 * score + source
            value = r.w.full(net, terms, h, score)
            self.assertTrue(bool(((lo <= value) & (value <= hi)).all()))

    def test_masked(self):
        x = torch.arange(12).reshape(4, 3)
        sub = r.take(c.w.a.Inputs(x, x), torch.tensor([False, False, True, False]))
        self.assertEqual(sub.history.tolist(), [[6, 7, 8]])
