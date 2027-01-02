import unittest

import rtm_repair_memodaydory_swiftparrot as s
import torch


class Policy(unittest.TestCase):
    def test_dependent(self):
        p = torch.ones((1, 16), dtype=s.D) / 16
        signs = s.pf.r.ROWS[None] > 0
        votes = signs[:, :, [0, 1, 3]].transpose(1, 2)
        self.assertEqual(
            s.decision_tree(p, p, votes, False).tolist(), [[1, 1, 1, 1, 1]]
        )
        self.assertEqual(s.decision_tree(p, p, votes, True).tolist(), [[7, 7, 0, 7, 7]])

    def test_adaptive(self):
        p = torch.ones((1, 16), dtype=s.D) / 16
        g, a, b, _ = s.pf.r.ROWS.T > 0
        v = torch.where(g, a, b)[None, None]
        self.assertEqual(s.decision_tree(p, p, v, True).tolist(), [[3, 3, 0, 4, 4]])

    def test_boundary(self):
        self.assertIsNone(s.thresholds(8)["2.0"]["free"])
        self.assertEqual(s.thresholds(9 - s.HISTORY - 1)["0.0"]["free"], s.SETUP + 1)
