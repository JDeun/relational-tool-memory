import unittest

import rtm_repair_memodaydory_earwig as z
import torch


class Suffix(unittest.TestCase):
    def test_delta(self):
        ctx = z.t.make(359110)
        net = ctx.nets[-1]
        p = ctx.prev[-1]
        x = ctx.ctx.net.w["model.embed_tokens.weight"][4:5]
        d = torch.full_like(p.state, 0.01)
        high = z.m.native(net, 4, p._replace(state=p.state + d), x)[0]
        base = z.m.native(net, 4, p, x)[0]
        out = z.transport(net, p, x, d)
        torch.testing.assert_close(high.state - base.state, out, atol=1e-10, rtol=0)

    def test_empty(self):
        c = z.t.make(359111)
        x = z.slice_state(c.prev, torch.tensor([], dtype=torch.long))
        self.assertEqual(len(x[0].tail), 0)

    def test_convergence(self):
        ctx = z.t.make(359112)
        d = z.c.sample(359113, 1, 4, 16, 10)
        model = z.c.Model(
            torch.tensor([0.1, 0.0, 0.0], dtype=z.DT),
            lambda x: torch.ones(len(x), 1, dtype=z.DT),
        )
        old = z.retain(z.c.trace(ctx, d.words, model, edit=z.EDIT))
        new, stats = z.repair(ctx, d.words, model, old, False)
        self.assertEqual(stats["full"], 8)
        self.assertEqual(stats["drain"], 12)
        self.assertEqual(stats["transport"], 12)
        baseline = z.c.trace(ctx, d.words, model)
        check = z.verify(ctx, model, new, baseline, d.words[:, :3])
        self.assertLess(max(check.values()), 1e-8)

    def test_mask(self):
        stack = z.t.make(359115)
        ctx = stack.prev
        target = z.slice_state(ctx, torch.tensor([0, 0]))
        ref = target[0].state.clone()
        z.place(target[0], ctx[0]._replace(state=ctx[0].state + 1), torch.tensor([1]))
        self.assertTrue(torch.equal(target[0].state[0], ref[0]))
        torch.testing.assert_close(target[0].state[1] - ref[1], torch.ones_like(ref[1]))
