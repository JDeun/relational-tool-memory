"""Hand cases for the residual and equal-budget split."""

import unittest
from itertools import product
from types import SimpleNamespace

import rtm_repair_memodaydory_porthole as p
import torch


class TestPorthole(unittest.TestCase):
    def test_equal_training_counts(self):
        rows = torch.tensor(list(product(range(8), range(4), range(4), range(2))))
        tools, bits, edit, order = rows.T
        x = torch.zeros(len(rows), 20, 8, dtype=torch.float64)
        roles = torch.stack((bits, order), 1)
        v = p.r.law.ss.Scene(
            x, tools, (), roles, roles, edit, order, bits, bits, bits, bits
        )
        arms = p.training(dict.fromkeys(p.law.PANELS, v))
        for panel in p.law.PANELS:
            a, b = (arms[k][panel] for k in p.ARMS)
            self.assertEqual(len(a.x), 128)
            self.assertEqual(len(b.x), 128)
            self.assertTrue((a.correction < 2).all())
            self.assertTrue((torch.bincount(b.correction * 4 + b.marker) == 8).all())
            self.assertTrue((torch.bincount(2 * b.correction + b.order) == 16).all())

    def test_score_transfer(self):
        x = torch.arange(8, dtype=torch.float64).reshape(1, 1, -1)
        dx = x.clone()
        dx[:, :, :4] = 0
        h = 2 - x
        w = torch.arange(17, dtype=torch.float64) - 8
        old = p.r.bias(p.r.join(x, h - dx)) @ w
        new = p.r.bias(p.r.join(x, h)) @ p.remap(w)
        self.assertTrue(torch.equal(old, new))
        with self.assertRaises(ValueError):
            p.remap(w[:-1])

    def test_input_control_and_replay(self):
        cfg, weights, _ = p.cw.fixture(125)
        net = p.cw.Dory(cfg, weights, p.cw.recurrent)
        tools = torch.arange(8)
        x = torch.cos(torch.arange(8 * 20 * 8, dtype=torch.float64) / 174).reshape(
            8, 20, 8
        )
        v = SimpleNamespace(
            x=x, tools=tools, role=torch.stack([tools % 2, 1 - tools % 2], 1)
        )
        prefix = p.r.prepare(net, v)
        empty = p.r.prepare(net, SimpleNamespace(x=torch.zeros_like(x)))
        mass = torch.tensor([[0.1, 0.2, 0.4, 0.3]], dtype=x.dtype).repeat(8, 1)
        logits = torch.tensor([[-0.3, 0.4]], dtype=x.dtype).repeat(8, 1)
        estimate = p.r.law.Estimate(logits, logits, mass, p.r.law.independent(mass))
        pair = p.r.write(net, prefix, mass, p.cw.infer(p.cw.evidence(v).original))
        design = p.features(net, prefix, empty, pair)
        self.assertTrue(torch.equal(design["internal"][:, :, :8], design["raw"]))
        self.assertFalse(torch.equal(design["internal"], design["blank"]))
        w = {
            k: 1 + torch.arange(a.size(-1) + 1, dtype=x.dtype)
            for k, a in design.items()
        }
        _, _, start, end, updates = p.run(net, v, prefix, empty, estimate, w)
        self.assertLess(max(start[2], end[2]), 1e-9)
        self.assertEqual(sum(row["xp"] for row in updates.values()), 8)
        self.assertTrue(torch.equal(start[1]["removed"], end[1]["removed"]))
