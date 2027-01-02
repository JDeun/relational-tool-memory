import unittest

import rtm_repair_memodaydory_ytterbium as y
import torch


class Ytterbium(unittest.TestCase):
    def test_features(self):
        x = torch.tensor([[1, 2, 3]])
        self.assertEqual(y.factors(x).tolist(), [[3, 6, 2, 3]])

    def test_edit(self):
        x = torch.tensor([[-1, 2, 3]])
        z = y.factors(x)
        y.correct(x, z)
        self.assertEqual(z.tolist(), [[3, 6, 2, 3]])
        y.correct(x, z)
        self.assertEqual(z.tolist(), [[-3, 6, -2, 3]])

    def test_boundary(self):
        with self.assertRaises(ArithmeticError):
            y.check(torch.zeros(1), torch.tensor([-1e-12]))

    def test_zero(self):
        stack = y.t.make(23)
        basis = torch.zeros(4, 4, 3, 2, dtype=y.t.DT)
        mem = y.prepare(stack, 4)
        coeff = torch.ones(1, 4, dtype=y.t.DT)
        a = y.literal(stack, 4, basis[None])
        b = y.compact(stack, mem, coeff, y.project(mem, basis))
        self.assertLess(y.check(a, b), 1e-10)
