import unittest

import rtm_repair_memodaydory_magnet as m
import torch


class MagnetTest(unittest.TestCase):
    def test_do(self):
        grid = torch.tensor([[0, 0.7, -1], [0, 0.7, 1]], dtype=torch.double)
        x, z = m.verify(grid, 12, torch.Generator().manual_seed(10))
        self.assertTrue((x[0] != z[0]).all())
        self.assertTrue((x[1] == z[1]).all())

    def test_parity(self):
        x = torch.tensor([[2, 1, 2, 1, 0, 2], [0, 2, 0, 2, 2, 2]], dtype=torch.double)
        a, b = m.orient(x)
        c, d = m.orient(m.b.reflect(x))
        self.assertTrue(a.equal(c))
        self.assertTrue(b.equal(d * d.new_tensor(m.PARITY)))
        self.assertEqual(b[1].tolist(), [0, 1, 0, 1, 0, 1, 0, 1, 0])

    def test_size(self):
        x = torch.tensor([[3, 0, 1, 2, 1, 1]], dtype=torch.double)
        self.assertEqual(m.design(x, "quadratic").shape, (1, 27))

    def test_pair(self):
        x = torch.tensor([[0.0, 1.0, 0.5, 0.25]])
        self.assertEqual(
            m.cross(x, torch.tensor([-1.0])).tolist(),
            [[0, 1, 0.5, 0.25, -1, 0, -1, -0.5, -0.25]],
        )
