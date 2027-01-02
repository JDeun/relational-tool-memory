import unittest

import rtm_repair_memodaydory_purpleheron as t
import torch


class Frozen(unittest.TestCase):
    def test_missing(self):
        x = {
            "signal": torch.ones(1, 4, 5, dtype=t.D),
            "last": torch.zeros(1, 4, 3, dtype=t.D),
            "q": torch.tensor([[1.0, 0.0, 0.0]], dtype=t.D),
        }
        w = torch.ones(5, dtype=t.D)
        self.assertEqual(t.early(x, w).item(), -0.5)
        self.assertEqual(t.projected(x, w, 2).shape, (1, 4, 2, 2))

    def test_unused(self):
        x = torch.tensor([[0, 1, 0, 0]])
        a = torch.tensor([0.55], dtype=t.D)
        last, _ = t.c.paths(x, a, a, 2)
        self.assertEqual(float(last[:, :, 2].abs().sum()), 0)
