import unittest

import rtm_repair_memodaydory_greyhen as r
import torch


class Identity(unittest.TestCase):
    def test_update(self):
        x = torch.zeros(2, 4, 8)
        x[:, :3, 1] = torch.tensor([-1, 1, -1])
        q = torch.arange(2)
        self.assertEqual(r.latest(x, q).tolist(), [2, 1])
        self.assertEqual(
            r.label(x, q, torch.tensor([[1, 1, -1], [1, 1, -1]])).tolist(), [-1, 1]
        )

    def test_gradient(self):
        _, _, net, w = r.init(38709999)
        z = torch.ones(2, 4, 8, dtype=r.D, requires_grad=True)
        r.scores(net, w, z).sum().backward()
        self.assertGreater(z.grad[:, 0].abs().sum().item(), 0.0)
