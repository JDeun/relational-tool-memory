import unittest

import rtm_repair_memodaydory_elderharrier as m
import torch


class Budget(unittest.TestCase):
    def test_sizes(self):
        for n in (32, 64):
            a, b = m.budget(n)
            self.assertEqual((a * n, b * n), (1536, 4096))

    def test_bounds(self):
        u = torch.tensor([-1.0, 0.0, 0.0, 1.0], dtype=torch.float64)
        self.assertEqual(m.level(u), 1)
        self.assertEqual(m.level(0.5 * u), 0)
        for k in m.GRID:
            self.assertLessEqual(float(m.scale(u, k).abs().max()), 0.98)
