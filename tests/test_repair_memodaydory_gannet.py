"""Hand distributions for GANNET consistency checks."""

import unittest

import rtm_repair_memodaydory_gannet as g
import torch


class GannetTests(unittest.TestCase):
    def test_matching_marginals(self):
        ans = torch.zeros(1, 4, dtype=torch.float64)
        joint = torch.zeros(1, 3, 8, dtype=torch.float64)
        self.assertEqual(g.audit(ans, joint), {"tv": 0.0, "negative": 0})

    def test_inconsistent_port(self):
        ans = torch.tensor([[5.0, 1.0, 1.0, 1.0]], dtype=torch.float64).log()
        joint = ans.repeat(1, 3, 2)
        joint[:, 2] = 0
        report = g.audit(ans, joint)
        self.assertAlmostEqual(report["tv"], 3 / 8)
        self.assertEqual(report["negative"], 1)
