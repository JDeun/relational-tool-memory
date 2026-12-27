import unittest

import rtm_repair_memodaydory_mountaingem as m
import torch


class Checks(unittest.TestCase):
    def setUp(self):
        self.axes = torch.eye(8, dtype=m.D)[:3]
        self.model = m.h.Model(self.axes, m.h.LAWS["usual"])
        self.net = m.Reader(self.model, "adapter", self.axes.flip(0))
        u, v, w = self.axes
        self.data = m.Data(
            torch.stack((u + w, v - u))[None],
            torch.ones(1, dtype=m.D),
            torch.full((1,), -0.6, dtype=m.D),
            torch.tensor([[0.25, 0.5, 0.25]], dtype=m.D),
            torch.zeros(1, 12),
        )

    def test_start(self):
        self.assertTrue(torch.equal(self.net.axes(), self.axes))
        self.assertFalse(self.net.core.requires_grad)
        self.assertTrue(self.net.side.requires_grad)
        x = self.net.read(self.data)[0].detach()
        self.assertAlmostEqual(x.item(), self.net.read(self.data, "expanded")[0].item())

    def test_write(self):
        p, (_, z, _, _) = self.net.read(self.data, "removed")
        self.assertEqual(z[0].tolist(), [[1.25, -1.25]] * 3)
        self.assertAlmostEqual(
            p.item(), self.net.plain(self.data.x, self.data.r).item()
        )

    def test_start_modes(self):
        for k in m.MODES:
            net = m.Reader(self.model, k, self.axes.flip(0))
            self.assertEqual(net.core.requires_grad, k != "adapter")
            self.assertEqual(
                net.core[0].item(), 0.0 if k in ("native", "seeded") else 1.0
            )
