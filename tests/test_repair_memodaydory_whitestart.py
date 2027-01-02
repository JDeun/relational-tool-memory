import unittest

import rtm_repair_memodaydory_whitestart as t
import torch


class Recovery(unittest.TestCase):
    def test_exact(self):
        u, v, w = torch.eye(3, dtype=t.D)
        v = 0.6 * u + 0.8 * v
        P = 4 * torch.outer(u, u)
        V = 9 * (0.5 * torch.outer(v, v) + 0.25 * torch.outer(w, w))
        cov = torch.eye(3, dtype=t.D)

        def hm(x):
            return torch.outer(x, u) + torch.outer(u, x)

        mats = torch.stack((3 * hm(v), 1.5 * hm(w)))
        fit = t.recover((P, V, P + V + cov, mats), u)
        self.assertTrue(torch.allclose(fit.vec, torch.stack((2 * u, 3 * v, 3 * w))))
        self.assertTrue(torch.allclose(fit.cov, cov))
        for expected, actual in zip((0.5, 0.25, 0.25), fit.law.c, strict=True):
            self.assertAlmostEqual(expected, actual)

    def test_floor(self):
        v = t.clip(torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=t.D))
        self.assertAlmostEqual(v[1, 1].item(), 0.05)
