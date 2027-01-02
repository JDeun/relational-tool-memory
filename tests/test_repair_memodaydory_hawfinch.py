import unittest

import rtm_repair_memodaydory_hawfinch as t
import torch


class Projection(unittest.TestCase):
    def test_nonorthogonal(self):
        x = torch.eye(8, dtype=t.D)
        u = x[0]
        v = 0.6 * u + 0.8 * x[1]
        moment = torch.outer(v, u) + torch.outer(u, v)
        self.assertTrue(torch.allclose(t.side_vectors(u, moment[None])[0], v))

    def test_cumulant(self):
        x = torch.tensor([[-2.0, 0.0], [2.0, 0.0]], dtype=t.D)
        self.assertEqual(t.cumulant(x).tolist(), [[32.0, 0.0], [0.0, 0.0]])

    def test_full_scores(self):
        x = torch.tensor([[[1.0, 2.0], [-2.0, 0.25]]], dtype=t.D)
        vec = torch.tensor([[1.0, 0.0], [0.6, 0.8], [-0.8, 0.6]], dtype=t.D)
        d = t.m.Input(
            x,
            torch.ones(1, dtype=t.D),
            torch.ones(1, 3, dtype=t.D),
            torch.ones(1, 2, dtype=t.D),
        )
        w, r = t.inputs(d, t.BASE)
        p = torch.tensor([[2.0, 0.5], [0.5, 1.0]], dtype=t.D)
        self.assertLess(
            t.verify(t.inside(d, w, r, vec, p), t.raw(d, w, r, vec, p)), 1e-10
        )
