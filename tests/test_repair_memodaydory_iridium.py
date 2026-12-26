import unittest

import rtm_repair_memodaydory_iridium as i
import torch


class Iridium(unittest.TestCase):
    def test_events(self):
        self.assertEqual(i.grid()[:3], [(-2, -2, -2), (-2, -2, -3), (-2, -2, -1)])
        self.assertEqual(i.grid()[-1], (2, 2, 3))

    def test_disjoint(self):
        self.assertFalse(set(i.c.GRID) & set(i.grid()))

    def test_sign_boundary(self):
        with self.assertRaises(ArithmeticError):
            i.verify(torch.tensor([-1e-15]), torch.zeros(1))

    def test_score(self):
        x = torch.tensor([0.25], dtype=i.t.DT)
        self.assertLess(i.verify(x, x + 1e-14), 1e-10)

    def test_copy(self):
        self.assertEqual(sum(z[4] != z[5] for z in i.Z), 32)
