import unittest

import torch

from research.runtime.rtm_binding_margin import calibrate, decide, margin


class MarginTest(unittest.TestCase):
    def test_rival_and_ties(self):
        s = torch.tensor(
            [[0.0, 0.0, 0.0, 3.0], [4.0, 4.0, 5.0, 0.0], [2.0, 4.0, 8.0, 3.0]]
        )
        self.assertEqual(decide(s, 2.0).tolist(), [0, 0, 2, 0])
        self.assertEqual(decide(s, 0.0).tolist(), [1, 0, 2, 0])
        self.assertEqual(decide(s[[0, 2, 1]], 0.0).tolist(), [2, 0, 1, 0])
        self.assertEqual(decide(s + 12, 2.0).tolist(), [0, 0, 2, 0])

    def test_clean_budget(self):
        for n in (1, 999, 1000, 2001):
            s = torch.zeros(3, n)
            s[2] = torch.arange(1, n + 1)
            self.assertEqual(decide(s, calibrate(s)).count_nonzero(), n // 1000)
            s[2] = 2
            self.assertFalse(decide(s, calibrate(s)).any())

    def test_fails_closed(self):
        for bad in (torch.zeros(2, 4), torch.full((3, 1), float("nan"))):
            with self.assertRaises(ValueError):
                margin(bad)
        with self.assertRaises(ValueError):
            calibrate(torch.zeros(3, 0))
        with self.assertRaises(ValueError):
            decide(torch.zeros(3, 1), -0.1)

    def test_unknown_order(self):
        from rtm_carry_online_budget_binding_margin import measure

        scores = torch.tensor([[9.0, 0.0, 1.0], [0.0, 9.0, 1.0], [0.0, 0.0, 1.0]])
        rows = measure(scores, 1.0)
        self.assertEqual(rows[:, :2].tolist(), [[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
        self.assertAlmostEqual(rows[0, 2], 0.01)
        self.assertAlmostEqual(rows[1, 2], -0.99)

    def test_risk_gate(self):
        from rtm_carry_online_budget_binding_margin import assess

        refs = (
            "conditional",
            "off",
            "directClass",
            "Qwen4388/direct",
            "Qwen4476/direct",
            "Qwen4388/internal/old",
        )
        row = {name: {"netOne": 0.0} for name in refs}
        row["Qwen4388/internal"] = {
            "falseRepair": 0.001,
            "correctRepair": 0.2,
            "netOne": 0.00101,
        }
        data = {str(i) + "/initial": row for i in range(4)}
        self.assertTrue(assess(data, "Qwen4388")["pass"])
        row["Qwen4476/direct"]["netOne"] = 0.00101
        self.assertFalse(assess(data, "Qwen4388")["pass"])
