import unittest

import rtm_repair_memodaydory_bustard as b
import torch


class Manual(unittest.TestCase):
    def test_plan(self):
        v = b.Visible(
            torch.tensor([[[-3.0], [3.0]], [[3.0], [3.0]]], dtype=b.D),
            torch.tensor([0, 1]),
            torch.tensor([0, 1]),
        )
        plan = b.plan(v, torch.ones(1, dtype=b.D), torch.tensor([0.0, 1.0], dtype=b.D))
        self.assertEqual(plan.request.tolist(), [True, False])
        self.assertEqual(plan.q[0].tolist(), [0.25, 1.0, 0.0])
        self.assertEqual(
            b.choose(plan.q, plan.request, torch.tensor([1, 1])).tolist(), [0.0, 0.75]
        )

    def test_history(self):
        group = torch.tensor([0, 0, 1, 1])
        a = torch.tensor([0, 1, 1, 1])
        r = b.reliability(group, a, a)
        self.assertEqual(r.tolist(), [0.75, 0.75, 0.5, 0.5])
        self.assertEqual(
            b.reliability(group, a, a, True).tolist(), [0.25, 0.75, 0.5, 0.5]
        )

    def test_row(self):
        class Dummy:
            def layer(self, x, j):
                return x * (j + 1)

        v = b.Visible(torch.tensor([[[1.0, 2.0], [3.0, 4.0]]]), None, None)
        h = b.states(Dummy(), v, torch.tensor([[0.0, 1.0, 0.5]]))
        self.assertEqual(h["internal"].tolist(), [[[2.0, 4.0], [6.0, 8.0], [4.0, 6.0]]])
        self.assertEqual(h["removed"].tolist(), [[[4.0, 6.0]] * 3])
