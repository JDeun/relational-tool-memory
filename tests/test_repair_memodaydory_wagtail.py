import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_wagtail as a
import torch


class Constraints(unittest.TestCase):
    def test_minimum(self):
        self.assertEqual(
            a.exact_fit([[1, 1, 0], [0, 0, 1]], [1, -1]), [Q(1, 2), Q(1, 2), Q(-1)]
        )

    def test_pivot(self):
        rows = [[0.25, 1.0, 0], [3.0, 2.0, 5]]
        w = a.exact_fit(rows, [0, 1])
        self.assertEqual([a.dot([Q(v) for v in x], w) for x in rows], [0, 1])

    def test_dependent(self):
        self.assertIsNone(a.exact_fit([[1.0, 2], [2, 4]], [0, 1]))

    def test_scale(self):
        b = torch.tensor([[1.0, 0.0]], dtype=a.DT)
        u = torch.tensor([[0.0, 0.0]], dtype=a.DT)
        v = torch.tensor([[0.0, 2.0]], dtype=a.DT)
        t = torch.tensor([-0.5, 0.0, 0.5], dtype=a.DT)
        z, r = a.expanded((b, u, v, u, v, 0.5), t)
        self.assertEqual(z[:, 0, 1].tolist(), [-1.0, 0.0, 1.0])
        self.assertTrue(bool((r > 0).all()))

    def test_grid(self):
        grid = [v for row in a.BANDS.values() for v in row]
        self.assertEqual(len(set(grid)), 136)
        self.assertEqual(set(grid), {-t for t in grid})
        self.assertNotIn(0.0, grid)
