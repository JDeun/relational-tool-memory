import unittest

import rtm_repair_memodaydory_whitestork as t
import torch


class LastReport(unittest.TestCase):
    def test_latest(self):
        x = torch.arange(64, dtype=t.D).view(2, 4, 8)
        x[:, :3, 1] = torch.tensor([[1, -1, -1], [-1, 1, 1]])
        w = torch.ones(2, 3, 6, dtype=t.D)
        a = t.scan(w, x)
        b = t.closed(w, t.last(x))
        torch.testing.assert_close(a, b)
        x[:, 1, 2:] = -100
        torch.testing.assert_close(a, t.scan(w, x))

    def test_expand(self):
        z = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=t.D)
        v = t.expand(z)
        self.assertEqual(v.shape[1], 28)
        self.assertEqual(v[0, 7].item(), 2.0)
