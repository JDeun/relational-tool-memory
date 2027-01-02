import unittest

import rtm_repair_memodaydory_fluorine as f
import torch


class Fluorine(unittest.TestCase):
    def test_sign(self):
        self.assertEqual(f.scalar((0, -2, -1)), [-1, 1, -1, -1])

    def test_consistency(self):
        for row in f.GRID:
            x, y, c, _ = f.scalar(row)
            self.assertEqual(x * y, c)

    def test_inputs(self):
        self.assertEqual(len(f.GRID), 100)
        self.assertFalse(set(f.GRID) & set(f.r.c.GRID))

    def test_cross(self):
        with self.assertRaises(ArithmeticError):
            f.direct_error(torch.tensor([-1e-14]), torch.zeros(1))

    def test_exact(self):
        self.assertEqual(f.direct_error(torch.ones(4), torch.ones(4)), 0)
