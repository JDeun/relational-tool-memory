"""Small external reference paths for the two-reader problem."""

import unittest
from types import SimpleNamespace

import rtm_repair_memodaydory_stonecurlew as s
import torch


class TestChecks(unittest.TestCase):
    def test_joint(self):
        self.assertEqual(s.L(s.ZERO).tolist(), [1, 1])
        torch.testing.assert_close(
            s.L((1, 0, 0, 1)), torch.full((2,), 7 / 64, dtype=s.j.g.D)
        )
        self.assertGreater(s.L((2, 0, 0, 0))[0], s.L((0, 0, 2, 0))[0])
        self.assertEqual(len(s.FIXED), 28)

    def test_gated(self):
        def plan(state, _, __):
            if sum(state) == 0:
                return 0, 0
            return 0, (1 if state == (0, 1, 0, 0) else None)

        leaves = s.strategy(plan, (0, 1), 2)
        self.assertEqual(sum(leaves.values()), 3)
        table = {k: (int(k[0] + k[2] > 0), 0) for k in leaves}
        result = s.integrate(leaves, table, 1, 2)
        self.assertAlmostEqual(result["hits"], 63 / 64)
        self.assertAlmostEqual(result["local"], 1)
        self.assertAlmostEqual(result["fresh"], 1 / 8)
        self.assertAlmostEqual(result["cost"], 0.75)

    def test_aggregation(self):
        m = torch.ones(2, 2, dtype=s.j.g.D)
        v = m * torch.tensor([-1, 1])
        rows = s.count_all((m, v), SimpleNamespace(y=torch.ones(2, dtype=torch.bool)))
        self.assertEqual(rows[0, 0, 2, 0], (2, 1))
        self.assertEqual(rows[0, 0, 0, 2], (0, 0))

    def test_full(self):
        for a, b in s.FIXED:
            leaves = s.fixed(a, b)
            self.assertEqual(sum(leaves.values()), 2 ** (a + b))
            z = s.integrate(leaves, {k: (1, 0) for k in leaves}, -1, 1)
            self.assertAlmostEqual(z["hits"], 1)
            self.assertAlmostEqual(z["cost"], a / 2 + b)
