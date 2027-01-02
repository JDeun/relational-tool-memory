import unittest

import rtm_repair_memodaydory_dredge as d
import torch


class TestDredge(unittest.TestCase):
    def test_marginal(self):
        x = torch.eye(4, dtype=torch.double)[None]
        summary = d.other(x, torch.tensor([0]))
        self.assertEqual(
            (summary["edits"], summary["other"], summary["drift"]), (2, 0, 0)
        )
        changed = x.clone()
        changed[:, 1] = x[:, 3]
        self.assertEqual(d.other(changed, torch.tensor([0]))["offTie"], 1)

    def test_solo_brier(self):
        p = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.double)
        y = torch.tensor([[0, 1]])
        s = d.audit(p, y, torch.tensor([1]))
        self.assertEqual(
            (s["distance"], s["rawCrossed"], s["projectedObserved"]), (0.5, 2.0, 0.5)
        )

    def test_success_at_one_reply(self):
        x = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.double)
        y = torch.ones((1, 2), dtype=torch.long)
        s = d.audit(x, y, torch.tensor([0]))
        self.assertEqual((s["worseObserved"], s["violations"]), (1, 0))
