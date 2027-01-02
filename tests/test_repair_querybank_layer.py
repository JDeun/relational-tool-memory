import unittest

import numpy as np
import torch
from rtm_repair_querybank_layer import QueryMemory, strengths


class Episodic(unittest.TestCase):
    def setUp(self):
        self.module = QueryMemory(
            np.tile(np.eye(4), (16, 4, 1, 1)), torch.tensor([1.0, 0.0])
        )
        self.x = torch.tensor([[[1.0, 0], [1.0, 0], [0, 1], [0, 1], [1.0, 0]]])
        self.v = torch.tensor([[0, 1, 0, 1]])
        self.y = torch.tensor([[1, 1, -1, -1]])

    def test_agree(self):
        parts, a, e = self.module.retrieve(self.x, self.y, self.v, torch.tensor([0.25]))
        self.assertEqual(a.item(), 1.0)
        self.assertEqual(e.item(), 0.75)
        self.assertTrue((parts == 1).all())
        _, a, e = self.module.retrieve(self.x, -self.y, self.v, torch.tensor([1.0]))
        self.assertEqual(a.item(), -1.0)
        self.assertEqual(e.item(), 0.0)

    def test_conflict_and_invalid(self):
        _, a, _ = self.module.retrieve(
            self.x, torch.tensor([[1, -1, -1, 1]]), self.v, torch.tensor([0.0])
        )
        self.assertEqual(a.item(), 0.0)
        with self.assertRaises(ValueError):
            self.module.retrieve(self.x, self.y, 1 + self.v, torch.tensor([0.0]))
        with self.assertRaises(ValueError):
            self.module.retrieve(self.x, self.y.abs(), self.v, torch.tensor([0.0]))

    def test_bounds_and_routing(self):
        u, a, e = torch.tensor([0.6]), torch.tensor([-1.0]), torch.tensor([-0.4])
        _, d, dot = self.module.write(self.x[:, 0], e, 0.04)
        self.assertAlmostEqual(dot.item(), -0.016)
        self.assertAlmostEqual(d.item(), 0.016)
        self.assertEqual(strengths(4, u, a, e)[0].item(), -e.item())
        self.assertEqual(strengths(5, u, a, e)[0].item(), -1.0)
        self.assertAlmostEqual(strengths(15, u, a, e)[1].item(), 0.2)
        with self.assertRaises(ValueError):
            self.module.write(self.x[:, 0], u + 1, 0.04)
