import math
import unittest

import rtm_repair_memodaydory_avocet as a
import torch


class Coupling(unittest.TestCase):
    def test_residual_mass(self):
        p = torch.tensor([[0.75, 0.125, 0.125]], dtype=torch.double).repeat(8, 1)
        q = p.new_tensor([[0.25, 0.25, 0.5]]).repeat(8, 1)
        u = ((torch.arange(8, dtype=torch.double) + 0.5) / 8)[:, None]
        i = (p.cumsum(1) <= u).sum(1)
        out = a.couple(p, q, u, i)
        self.assertEqual(out.tolist(), [0, 0, 1, 2, 2, 2, 1, 2])
        self.assertEqual(float((out == i).double().mean()), 0.5)
        self.assertEqual(a.marginal_error(p, q), 0)

    def test_no_edit(self):
        p = torch.tensor([[0.75, 0.25], [0.25, 0.75]])
        u = p.new_tensor([[0.01], [0.34]])
        i = torch.tensor([0, 1])
        self.assertTrue(torch.equal(a.couple(p, p, u, i), i))

    def test_invalid_bin(self):
        with self.assertRaises(ArithmeticError):
            a.bin_position(
                torch.tensor([[0.5, 0.5]]), torch.tensor([[0.8]]), torch.tensor([0])
            )

    def test_radius(self):
        p = torch.tensor([[0.5, 0.5]], dtype=torch.double)
        u = p.new_tensor([[0.25]])
        bounds = p.new_tensor([[[0, 2], [2, 0]]])
        rad = a.radius(p, u, torch.tensor([0]), bounds)
        self.assertAlmostEqual(float(rad), (math.log(3) - a.s.EPS) / 2, places=12)

    def test_left_edge(self):
        p = torch.tensor([[0.25, 0.75]], dtype=torch.double)
        i = torch.tensor([1])
        u = p.new_tensor([[0.25]])
        self.assertEqual(float(a.radius(p, u, i, torch.ones(1, 2, 2))), 16.0)
