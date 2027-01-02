"""Tiny examples for single-head correction and readout comparisons."""

import unittest
from types import SimpleNamespace

import rtm_repair_memodaydory_mintaka as a
import torch


class TinyBook:
    @staticmethod
    def raw(q):
        return (q >= 0.75,)


class MintakaTest(unittest.TestCase):
    def test_first_entry(self):
        seq = [int(x.item()) for _, x in a.edits(torch.tensor([0]))]
        self.assertEqual(seq, [20, 10, 5, 1, 2, 3, 4])

    def test_last_entry(self):
        seq = [int(x.item()) for _, x in a.edits(torch.tensor([39]))]
        self.assertEqual(seq, [19, 29, 34, 35, 36, 37, 38])

    def test_compare(self):
        x = torch.tensor([[0.5, 0.875], [0.25, 0.25]])
        y = torch.tensor([[0.375, 0.625], [0.25, 0.25]])
        result = a.changes(TinyBook(), x, y)
        self.assertEqual(result["scores"], [1, 1])
        self.assertEqual(result["cause"], [1, 0])
        self.assertEqual(result["policy"], [0, 1])

    def test_finite(self):
        with self.assertRaises(ArithmeticError):
            a.changes(TinyBook(), torch.tensor([[float("nan")]]), torch.tensor([[0.0]]))

    def test_exact(self):
        x = torch.tensor([1.0], dtype=torch.float64)
        with self.assertRaises(ArithmeticError):
            a.require_equal(x, x + 1e-14, "drift")

    def test_rewrite(self):
        base = torch.zeros((2, 4, 3, 2), dtype=a.m.u.DT)
        mem = SimpleNamespace(previous=SimpleNamespace(state=base))
        store = base + 3
        x = a.m.features(torch.tensor([0, 39]))
        t = torch.ones(53, dtype=a.m.u.DT)
        a.overwrite(mem, store, x, t, 1)
        a.overwrite(mem, store, x, t, 3)
        self.assertEqual(store[:, :, 0, 0].tolist(), [[3, -1, 3, 0], [3, 1, 3, 1]])
        self.assertEqual(int(base.count_nonzero()), 0)
