import unittest

import rtm_repair_memodaydory_grassbird as g
import torch


class Check(unittest.TestCase):
    def test_delta(self):
        q = torch.tensor([[[1.0, 0.0, 0.0]]], dtype=g.D)
        k = q[:, None]
        v = torch.tensor([[[[2.0, 4.0], [4.0, 2.0]]]], dtype=g.D)
        beta = q.new_ones(1, 1, 2) / 2
        decay = q.new_ones(1, 2) / 2
        for f in (g.expansion, g.mat_step):
            y, prior = f(q, k, v, beta, decay, None)
            z, _ = f(q, k, v, beta, decay, prior)
            torch.testing.assert_close(y * 3**0.5, v[:, 0] / 2)
            torch.testing.assert_close(z * 3**0.5, 5 * v[:, 0] / 8)

    def test_native(self):
        cfg, w, ids = g.fixture(4401099, rows=4, length=2)
        net = g.Dory(cfg, w, g.recurrent)
        x = w["model.embed_tokens.weight"][ids]
        d = x.new_ones(8) / 8**0.5
        r = x.new_tensor([0.5, -0.5, 0.25, -0.25])
        context = r > 0
        full = g.run(net, x, d, r, context, route=torch.full((4,), 4), write=False)
        torch.testing.assert_close(full.last, net.layer(net.layer(x, 0), 1)[:, 1])
        for j in range(4):
            z = torch.full((4,), j)
            a = g.run(net, x, d, r, context, route=z)
            b = g.run(net, x, d, r, context, g.expansion, route=z)
            self.assertLess(g.maximum(a, b), g.TOL)

    def test_cost(self):
        self.assertEqual(
            [g.cost(i)["projection_dots"] for i in (0, 2, 4)], [90, 108, 144]
        )
