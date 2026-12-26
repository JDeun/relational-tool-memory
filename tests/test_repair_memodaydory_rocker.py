import unittest

import rtm_repair_memodaydory_rocker as r
import torch


class RockerTest(unittest.TestCase):
    def test_choice(self):
        a = torch.zeros(3, 5, dtype=torch.long)
        h = torch.zeros(3, dtype=torch.long)
        s = r.k.Plan(
            (a, h), (a + 1, h + 1), (a + 2, h + 2), torch.tensor([True, False, True])
        )
        raw = (torch.tensor([0, 7, 1]), torch.tensor([1, 0, 1]))
        plan, use = r.choose_plan(s, raw, torch.arange(3), "select", 0)
        self.assertEqual(plan[1].tolist(), [2, 0, 1])
        self.assertTrue(use.equal(s.buy))
        self.assertEqual(int(a.sum()), 0)

    def test_no_check(self):
        x = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        plan = r.k.choose(x, "F")
        (answers, first), use = r.choose_plan(plan, None, torch.tensor([0]), "never", 0)
        self.assertFalse(use.any())
        self.assertEqual(first.tolist(), [1])
        self.assertEqual(answers[0, 1:3].tolist(), [0, 1])

    def test_outcomes(self):
        trace = torch.tensor([[0, 1, 0], [0, 2, 0]])
        use = torch.tensor([False, True])
        a = torch.tensor([[False, False], [True, True]])
        b = torch.tensor([[True, False], [True, False]])
        v = r.tally((trace, use, a), (trace, use, b)).sum(0)
        self.assertEqual(v.tolist(), [2, 2, 1, 1, 2, 0, 0, 1, 1, 1, 0, 1, 1])
