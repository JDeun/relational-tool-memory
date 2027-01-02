"""Check sharpness, ties, and actual selective execution on hand fixtures."""

import unittest

import rtm_repair_memodaydory_hatchway as h
import torch
from test_repair_memodaydory_gunport_read import small


class Hatchway(unittest.TestCase):
    def test_alignment(self):
        net, *_ = small()
        p = "model.layers.0.mixer."
        w = torch.arange(49, dtype=torch.float64) / 49
        c = (net.w[p + "out_proj.weight"].T @ w[40:48]) * net.w[p + "norm.weight"]
        g = c.reshape(2, 4)
        v = (2 * g / torch.linalg.vector_norm(g, dim=1, keepdim=True)).flatten()
        self.assertAlmostEqual(float(h.bound(net, w)), float(v @ c))

    def test_ties(self):
        s = torch.tensor([0.0, 1.0, 0.5], dtype=torch.float64)
        w = h.sp.prior()
        w[48] = 1.0
        z = torch.zeros(3, 8, dtype=s.dtype)
        _, _, mask = h.masks(s, z, torch.tensor([0.0, 1.0, 0.25]), w, 1.0)
        self.assertEqual(mask.tolist(), [True, False, True])

    def test_partial(self):
        net, v, _, est, b = small()
        w = h.sp.prior() + 0.08 * torch.sin(torch.arange(49, dtype=v.x.dtype))
        for a in ([0.0] * 4, [1.0] * 4, [1.0, 0.0, 1.0, 0.0]):
            counts, error = h.endpoint(
                net, v, est.joint, b.pair.table, w, torch.tensor(a, dtype=w.dtype)
            )
            self.assertEqual(counts["rows"], counts["active"] + counts["skipped"])
            self.assertLess(error, 1e-9)
