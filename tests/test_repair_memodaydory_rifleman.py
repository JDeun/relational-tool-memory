import unittest

import rtm_repair_memodaydory_rifleman as r
import torch


class Check(unittest.TestCase):
    def test_minimum(self):
        idx = torch.tensor([0, 0, 1, 1])
        y = torch.tensor([True, False, True, True])
        a = -torch.ones(4)
        self.assertEqual(r.calibrate(idx, y, a, -a, 3).tolist(), [False, True, False])

    def test_gate(self):
        h = torch.ones(3, 5, dtype=torch.long)
        x = torch.zeros(3, 2, 8, dtype=torch.float64)
        x[:, 1, 0] = 1
        x[2, 0, 0] = 1
        data = r.a.Inputs(x, h)
        d = torch.eye(8, dtype=torch.float64)[0]
        z = torch.tensor([0, 1, 1])
        ev = r.a.Selection(z, z, z, x.new_tensor([0.02, 0.5, -0.9]))
        self.assertEqual(r.bucket(data, d, ev).tolist(), [0, 10, 15])
        blank = r.run(
            None, data, d, ev, "write", table=torch.zeros(16, dtype=torch.bool)
        )
        self.assertTrue(torch.equal(blank.score, ev.score))
        self.assertEqual(r.projection(blank, "write"), 0)

    def test_selection(self):
        cfg, w, ids = r.g.fixture(5101198, rows=6, length=2)
        net = r.g.Dory(cfg, w)
        x = w["model.embed_tokens.weight"][ids]
        data = r.a.Inputs(x, torch.ones(6, 5, dtype=torch.long))
        d = torch.eye(8, dtype=r.g.D)[4]
        z = torch.zeros(6, dtype=torch.long)
        ev = r.a.Selection(z, z, x.new_ones(6) * 0.5, x.new_zeros(6))
        coef = x.new_ones(9)
        gate = torch.tensor([True, False] * 3)

        def index(*args):
            return torch.arange(6)

        whole = r.run(net, data, d, ev, "write", coef)
        partial = r.run(net, data, d, ev, "write", coef, gate, indices=index)
        direct = r.run(net, data, d, ev, "write", coef, gate, r.g.expansion, index)
        self.assertLess(r.equal_run(partial, direct), r.g.TOL)
        torch.testing.assert_close(whole.score[gate], partial.score[gate])
        self.assertEqual(partial.score[~gate].abs().sum(), 0)
