"""Small fixed arrays test group accounting, independent of the scored trials."""

import unittest
from types import SimpleNamespace

import rtm_repair_memodaydory_gunport as g
import torch
from test_repair_memodaydory_gunport_read import small


class Gunport(unittest.TestCase):
    def test_direction(self):
        a = torch.tensor([[True, False], [False, False]])
        b = torch.tensor([[False, True], [False, True]])
        self.assertEqual(g.contrasts(a, b), (2, 1))

    def test_accounting(self):
        net, v, empty, est, b = small()
        y = torch.tensor(
            [[1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]], dtype=v.x.dtype
        ).repeat(2, 1)
        w = g.rd.heads([b], y)
        obs = g.rd.run(net, v, empty, est, w)
        case = SimpleNamespace(
            **vars(v),
            forced=y,
            gap=v.tools % 2 + 1,
            correction=v.tools % 2,
            order=1 - v.tools % 2,
        )
        pooled, detail, _, _ = g.summary(case, obs)
        self.assertFalse(detail["strictPass"])
        self.assertEqual(pooled["moved"]["scope"], 16)
        for name, row in pooled["measures"].items():
            total = sum(
                pooled["segments"][key][name]["hits"] for key in ("mode0", "mode1")
            )
            self.assertEqual(total, row["hits"])
        self.assertEqual(detail["tools"]["triangle"], [(0, 0)] * 8)
        with self.assertRaises(ArithmeticError):
            g.summary(case, (*obs[:-1], {}))
