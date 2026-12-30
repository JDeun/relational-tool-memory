import unittest

import rtm_repair_memodaydory_fernridgeauk as c
import torch


class Write(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.seed = 252566001

    def test_zero(self):
        params = tuple(
            torch.tensor(v, dtype=torch.float64) for v in c.b.init(self.seed)
        )
        traces = [c.b.collect(self.seed, 4, 3, c.m.train(self.seed, c.z.Clock))]
        data = c.b.prepare(traces)
        p, s = c.b.forward(data, params, -1, record=True)
        gate = torch.zeros((12, 8), dtype=torch.float64)
        for site in range(3):
            q, t = c.forward(data, params, gate, site, record=True)
            torch.testing.assert_close(q, p, atol=1e-12, rtol=0)
            torch.testing.assert_close(t[-1][0], s[-1][0], atol=1e-12, rtol=0)

    def test_gate(self):
        counts = c.m.train(self.seed, c.z.Clock)
        params, gates = c.fit(self.seed, counts, 2)
        self.assertTrue(all(v.numel() == 96 and v.abs().sum() > 0 for v in gates))
        self.assertTrue(all(not v.requires_grad for v in params))
        for row in c.validate(self.seed, counts, params, gates):
            self.assertEqual(row["scores"]["memory"], row["scores"]["direct"])
            self.assertEqual(row["diag"]["revision"], 3)
