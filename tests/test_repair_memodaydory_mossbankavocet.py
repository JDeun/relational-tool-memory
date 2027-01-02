import unittest

import rtm_repair_memodaydory_mossbankavocet as r
import torch


class Coupled(unittest.TestCase):
    def test_collisions(self):
        self.assertEqual(len(r.SEEDS), 8)
        x = torch.zeros(1, 2, 10, 2, dtype=torch.float64)
        x[0, 0, 0, 0] = 1.0
        ab = x.new_full((1, 2, 9), 0.4)
        _stages, edges, p, b = r.routes478(
            ab, x.new_tensor([[0.5, 0.5, 0.25]]), x.new_tensor([0.5])
        )
        r.close(p[:, [0, 2, 3]], x.new_tensor([[0.25, 0.075, 0.0]]))
        c = p * 0
        c[:, 0] = 1 / 16
        obs = torch.ones_like(x)
        obs[0, 0, :3] = x.new_tensor([[1.0, 0.5], [0.5, 1.0], [1.0, 0.0]])
        raw = r.support478(x, obs, edges)
        z, w, _y = r.moments478(raw, p, b, c)
        r.close(z, x.new_tensor([139 / 160]))
        r.close(w, x.sum((1, 3)))
        a, d = r.rates478(p, b, c)
        r.close(a[:, 0], x.new_tensor([1 / 6]))
        r.close(d[:, 0], x.new_tensor([0.5]))
        raw = r.support478(x, torch.ones_like(x), edges)
        r.close(r.moments478(raw, p, b, c)[2], p * 0)
        r.close(r.network478((p * 0, w, p * 0, w), p, r.init(60)), p * 0)

    def test_repair(self):
        z = r.study(range(452166001, 452166002))
        self.assertLess(z["stream_error"], 1.0e-10)
        self.assertEqual(len(z["switch"]["coupled_restored"]), 20)
        self.assertEqual(len(z["switch"]["coupled_training"]), 4)
