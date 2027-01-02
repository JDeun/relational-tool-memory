import unittest

import rtm_repair_memodaydory_seaway as x
import torch


class SeawayTest(unittest.TestCase):
    def test_repair(self):
        w = x.p.GRID.new_full((8, 6), 1 / 6)
        events = torch.zeros(8, 4, dtype=torch.bool)
        r = x.repair(w, events, 4)
        self.assertEqual(r["belief"], 4)
        self.assertFalse(events.any())

    def test_account(self):
        w = x.p.GRID.new_full((1, 6), 1 / 6)
        h = x.p.GRID[2:3]
        policy = x.p.policy(w, h, "joint")
        cases = x.c.draws(w, 8)
        control = x.c.responses(policy, "joint", cases, False)
        out = x.score({"matrix": policy}, w, h, cases, "joint", 4, control)["matrix"]
        self.assertEqual(out["expected"][3] - out["net16"], 1 / 512)
        self.assertEqual(out["byHazard"][2], out["sample"])

    def test_heterogeneous(self):
        h = torch.tensor([0, 1])
        cases = x.c.Cases(
            torch.arange(2),
            torch.arange(2),
            torch.zeros(2, 2, 2, dtype=torch.long),
            torch.tensor([2, 2]),
        )
        changed = x.s.shock(cases, h * 8, torch.tensor([0, 7]))
        self.assertEqual(changed.target.tolist(), [2, 3])

    def test_negative(self):
        w = {k: torch.eye(6, dtype=torch.double) for k in x.s.METHODS}
        w["exact"] = w["exact"].flip(0)
        with self.assertRaises(ArithmeticError):
            x.plans(w, torch.zeros(6), "F")
