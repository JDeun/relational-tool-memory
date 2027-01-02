import unittest

import rtm_repair_memodaydory_swampcrow as t
import torch


class Feedback(unittest.TestCase):
    def test_only_after(self):
        g = torch.Generator().manual_seed(42709090)
        x, _ = t.e.stream(g, 2)
        y = torch.tensor([-1.0, 1.0])
        z = t.attach(x, y, y > 0)
        self.assertTrue(torch.equal(x[:, :7], z[:, :7]))
        self.assertTrue(torch.equal(z[:, 7, 4], y))
        self.assertTrue(torch.equal(z[:, 8, 6], y * 2))
        self.assertTrue(torch.equal(z[:, 8, 2], x[:, 7, 2]))

    def test_ties(self):
        self.assertEqual(t.sign(torch.arange(-1, 2)).tolist(), [-1.0, -1.0, 1.0])
