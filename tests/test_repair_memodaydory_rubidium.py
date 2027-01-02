import unittest

import rtm_repair_memodaydory_rubidium as r
import torch


class Rubidium(unittest.TestCase):
    def test_inverse(self):
        z = (1, 1, -1, -1, 1, -1)
        self.assertEqual(r.flip(r.flip(z, 4), 4), z)

    def test_rows(self):
        a = torch.tensor([[1, -1, 1, -1], [1, 1, -1, 1]])
        self.assertEqual(r.changes(a, a.abs()), [0, 1, 1, 1])

    def test_journal(self):
        w = torch.arange(144, dtype=r.t.DT).reshape(6, 24) / 100
        z = (1, 1, 1, -1, 1, 1)
        result = r.trace(z, 4, 1, w)
        self.assertEqual(result["edit"][1], (2, 0, 0))
        self.assertEqual(result["fresh"][1], (2, 0, 1))
        self.assertLess(r.diff(result["old"][0], result["undo"][0]), 1e-10)

    def test_nonfinite(self):
        with self.assertRaises(ArithmeticError):
            r.diff(torch.tensor(float("nan")), torch.tensor(0.0))

    def test_nonzero(self):
        with self.assertRaises(ArithmeticError):
            r.diff(torch.zeros(1), torch.ones(1))
