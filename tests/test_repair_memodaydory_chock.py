import unittest

import rtm_repair_memodaydory_chock as c
import torch


class TestChock(unittest.TestCase):
    def test_single_history(self):
        ev, measured, _ = c.cw.record(c.cw.br.A, 1, 1)
        first = c.single((ev,))
        alt = c.layouts(first)
        self.assertEqual(alt.tolist(), [[[-1, -1, 1, -1], [-1, -1, 1, 1]]])
        self.assertTrue(torch.equal(c.single((measured,)), alt[:, 0]))

    def test_discrete(self):
        p = torch.tensor([[0.1, 0.2, 0.3, 0.4]], dtype=torch.double)
        q = c.project(p, torch.tensor([[0, 1, 1, 0]]), 2)
        self.assertEqual(q.tolist(), [[0.5, 0.5]])
        q = c.project(p, torch.tensor([[0, 3, 2, 3]]), 4)
        r = torch.ones(1, 8, dtype=p.dtype)
        theta = c.prior(4)
        pred = c.response(q, r, r, theta)
        self.assertEqual(pred[0, 1].item(), 0)
        torch.testing.assert_close(pred, q)
        self.assertEqual((theta.numel(), c.prior(2).numel()), (100, 66))
        self.assertEqual(float(c.calibrate(q, q, torch.tensor([[3]]))[0]), 0)

    def test_incremental(self):
        net = c.w.fit.network(682517)
        x = torch.arange(80, dtype=torch.double).cos().reshape(2, 5, 8)
        prefix = c.w.fit.ff.stream(net, x[:, :3])
        old = prefix.state.clone()
        z = x[:, 3].clone().requires_grad_()
        updated = c.advance(net, prefix, z)
        read = c.sp.differentiable(net, updated, x[:, 4])
        ref = net.layer(x, 0)[:, -1]
        torch.testing.assert_close(read, ref, atol=1e-10, rtol=0)
        self.assertTrue(torch.equal(old, prefix.state))
        grad = torch.autograd.grad(read.sum(), z)[0]
        self.assertGreater(float(grad.abs().sum()), 0)
        direct = c.cache.prepare(net, x[:, :4])
        for a, b in zip(updated, direct, strict=True):
            torch.testing.assert_close(a, b, atol=1e-10, rtol=0)

    def test_unknown_setting(self):
        ev = c.cw.record(c.cw.br.XOR, 0, 0)[0]
        other = c.cw.record(c.cw.br.XOR, 1, 0)[0]
        self.assertEqual(c.relation(ev), c.relation(other))
        self.assertEqual(len(c.relation(ev)), 3)
