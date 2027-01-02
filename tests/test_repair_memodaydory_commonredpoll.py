import unittest

import rtm_repair_memodaydory_commonredpoll as c
import torch


class Replace(unittest.TestCase):
    def test_tag(self):
        z = torch.tensor([[0, 2, 0]])
        w = c.paths(z, torch.tensor([0.5], dtype=c.D), torch.tensor([1.0], dtype=c.D))[
            0
        ]
        self.assertEqual(w.tolist(), [[[0, 0, 0], [0, 0, 1], [1, 0, 0]]])

    def test_rule(self):
        v = torch.arange(16, dtype=c.D).view(1, 4, 2, 2)
        w = torch.full((1, 4, 3), 0.125, dtype=c.D)
        torch.testing.assert_close(c.update(v, w, "write"), c.update(v, w, "direct"))

    def test_suffix(self):
        _, _, net, _ = c.r.init(40309991)
        x = torch.ones((1, 6, 8), dtype=c.D)
        values = torch.zeros((1, 4, 1, 2), dtype=c.D)
        w = torch.full((1, 4, 3), 0.125, dtype=c.D)
        q = torch.tensor([[1.0, 0.0, 0.0]], dtype=c.D)
        out, _ = c.run(net, x, values, w, q)
        self.assertTrue(torch.isfinite(out).all())
