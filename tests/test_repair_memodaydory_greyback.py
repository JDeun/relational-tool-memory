import unittest

import rtm_repair_memodaydory_greyback as r
import torch


class Gate(unittest.TestCase):
    def test_reports(self):
        x = torch.ones((1, 3), dtype=r.D)
        for k, v in zip(r.MODES, (13 / 14, 0.5, 0.5, 0), strict=True):
            self.assertAlmostEqual(float(r.posterior(x, k)[0]), v)

    def test_repair(self):
        x = torch.tensor([[0.0, -2.0], [1.0, -3.0], [4.0, -2.0]], dtype=r.D)
        a, b = torch.eye(2, dtype=r.D)
        y = torch.ones(3, dtype=r.D)
        costs, _ = r.project(x, (a, b), y * 13 / 14, y * 0.5, y)
        self.assertEqual([costs[k] for k in ("cache", "old", "extra")], [2, 1, 1])
