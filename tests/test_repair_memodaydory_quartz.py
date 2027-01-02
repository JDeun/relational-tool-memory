import unittest

import rtm_repair_memodaydory_quartz as q
import torch


class TestQuartz(unittest.TestCase):
    def test_bound(self):
        with self.assertRaises(ArithmeticError):
            q.error(torch.ones(1), torch.zeros(1))

    def test_nonfinite(self):
        with self.assertRaises(ArithmeticError):
            q.error(torch.tensor([float("nan")]), torch.zeros(1))

    def test_relabel(self):
        ctx = q.context(22, 1)
        self.assertIs(
            ctx.net.w["model.layers.2.norm.weight"],
            ctx.second.w["model.layers.0.norm.weight"],
        )

    def test_empty(self):
        ctx = q.context(23, 1)
        x = q.r.inputs(torch.tensor([0]), 1)
        a, b = q.writes(ctx, x, torch.ones(55, dtype=q.u.DT))
        self.assertTrue(torch.equal(b, ctx.previous.state))
        self.assertTrue(torch.equal(a[:, 3], ctx.mem.previous.state[:, 3]))
