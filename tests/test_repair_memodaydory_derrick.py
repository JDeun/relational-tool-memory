import unittest

import rtm_repair_memodaydory_derrick as d
import torch


class DerrickTests(unittest.TestCase):
    def test_ties(self):
        s = torch.tensor([1.0, -1.0])
        self.assertEqual(d.choice(s, -s, -s).item(), 0.625)
        self.assertEqual(d.choice(s, s, s).item(), 0)
        self.assertEqual(d.choice(s[:0], s[:0], s[:0]).item(), 0)

    def test_zero_is_negative(self):
        s = torch.ones(2)
        self.assertEqual(d.choice(s, -s, -s).item(), 0.5)

    def test_pairs(self):
        x = torch.tensor([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
        controls = x.clone()
        controls[0, 0] = -1
        controls[1, 0] = -1
        truth = x > 0
        tools = torch.tensor([0, 0, 1, 1])
        row, fails = d.grade({d.MAIN: x, "control": controls}, truth, tools)
        self.assertEqual(row["control"], [6, 2, 0, 0, 2, 0])
        self.assertEqual(fails, ["control"])
        controls[2, 1] = -1
        self.assertEqual(d.grade({d.MAIN: x, "control": controls}, truth, tools)[1], [])
