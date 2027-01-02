import unittest

import rtm_repair_memodaydory_coaster as c
import torch


class TestCoaster(unittest.TestCase):
    def test_counterfactual(self):
        actions = torch.tensor([[0, 1, 0, 1], [3, 3, 3, 3]])
        truth = torch.tensor([[True, False], [True, True]])
        realized = c.bits(c.pick(actions, torch.tensor([0, 2]))) == truth
        s = c.before(c.m.Plan(actions, None, None), truth, realized)
        self.assertEqual(
            s,
            {
                "pending": 1,
                "before": 2,
                "beforePairs": 1,
                "resolvedRight": 1,
                "resolvedWrong": 0,
            },
        )

    def test_utility(self):
        correct = c.bits(torch.arange(4))
        checks = torch.tensor([1, 0, 0, 2])
        for k in c.m.CRITERIA:
            s = c.score(correct, checks, k)
            self.assertEqual(s["net16"], {"H": 29, "J": 13, "balanced": 21}[k])
            self.assertEqual((s["hits"], s["pairs"], s["bothErrors"]), (4, 1, 1))

    def test_influence(self):
        a = c.bits(torch.tensor([3, 3, 2, 0, 1, 2]))
        b = c.bits(torch.tensor([1, 1, 1, 2, 0, 0]))
        t = c.transition(a, b, torch.tensor([0, 0, 1, 1, 1, 1]))
        self.assertEqual(t["individual"]["delta"], 3)
        self.assertEqual(t["individual"]["minDropSituation"], 1)
        self.assertEqual(t["pair"]["minDropTool"], 0)

    def test_tolerance(self):
        z = torch.tensor([0.0], dtype=torch.double)
        with self.assertRaises(ArithmeticError):
            c.difference(z, z + 1e-8)
