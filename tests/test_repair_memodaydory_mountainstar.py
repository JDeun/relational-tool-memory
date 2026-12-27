import unittest

import rtm_repair_memodaydory_mountainstar as m
import torch


class Checks(unittest.TestCase):
    def test_wiring(self):
        axes = torch.eye(8, dtype=m.D)[:3]
        x = torch.stack((axes[0] + axes[1], -axes[0] + axes[2]))
        p = m.project(x[None], axes)
        a = m.hidden(p, torch.ones(1))[0]
        self.assertEqual(a.tolist(), [[1.25, 0.5], [-0.5, -1.25], [1.25, -1.25]])

    def test_calibration(self):
        u, v, w = torch.eye(8, dtype=m.D)[:3]
        a = torch.stack((u + v, u + v))
        z = torch.stack((u - w, u - w))
        got = m.axes_from_checks(
            torch.stack((a, z)), torch.ones(2), u, torch.tensor([1.0, -1.0]), 1.0
        )
        self.assertTrue(torch.equal(got, torch.stack((u, v, w))))

    def test_likelihoods(self):
        axes = torch.eye(8, dtype=m.D)[:3]
        inp = m.m.Input(
            torch.stack((axes[0] + axes[1], -axes[0] + axes[2]))[None],
            -torch.ones(1, dtype=m.D),
            torch.ones(1, 3, dtype=m.D),
            torch.zeros(1, 2),
        )
        p = m.Model(axes, m.LAWS["usual"])
        w = torch.tensor([[0.5, 0.375, 0.125]], dtype=m.D)
        r = m.m.route(inp, p.law)
        z = m.project(inp.x, axes)
        prob = m.m.marginal(m.components(m.hidden(z, inp.o), r), w)
        self.assertAlmostEqual(float(prob), float(m.direct(inp, p, w)))
        self.assertAlmostEqual(float(prob), float(m.expanded(z, inp.o, r, w)))
