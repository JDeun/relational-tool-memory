import unittest

import rtm_repair_memodaydory_honeycreeper as h
import torch


class Moments(unittest.TestCase):
    def test_invariant(self):
        x = torch.tensor([[[1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]]], dtype=h.b.D)
        flip = x.clone()
        flip[:, :, 1] *= -1
        p, q = h.products(h.b.Observed(x, flip))
        self.assertTrue(torch.equal(p, q))
        self.assertEqual(p.tolist(), [[1.0, -1.0, -1.0]])

    def test_persistence(self):
        x = torch.tensor([[[1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]]], dtype=h.b.D)
        base, mix = h.estimate(h.b.Observed(x, x), h.b.Params(0.3, 0.4, 0.2))
        self.assertEqual(base.redraw, 0.2)
        self.assertEqual(mix.redraw, 0.0)
        self.assertAlmostEqual(mix.now**2, 0.99)
