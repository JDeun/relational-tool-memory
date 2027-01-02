import unittest

import rtm_repair_memodaydory_sorrel as s
import torch


class TestSorrel(unittest.TestCase):
    def test_optimal(self):
        x = torch.eye(24, dtype=s.DT)
        future = x[8:] * torch.arange(16, 0, -1, dtype=s.DT)[:, None]
        bases, bound = s.bases(x[:8], future)
        self.assertAlmostEqual(bound, 55)
        for b in bases.values():
            torch.testing.assert_close(b.T @ b, torch.eye(5, dtype=s.DT))
            self.assertEqual(float((x[:8] @ b).abs().max()), 0.0)
        self.assertAlmostEqual(float((future @ bases["both"]).square().sum()), bound)

    def test_nonzero_baseline(self):
        x = torch.eye(24, dtype=s.DT)
        base = torch.ones(1, 24, dtype=s.DT)
        axes = x[:5].T
        update = s.v.patch(base, axes, -torch.ones(1, 5, dtype=s.DT))
        self.assertEqual(float(update.square().sum()), 20.0)
