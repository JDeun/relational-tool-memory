import unittest

import torch
from rtm_repair_reliant_layer import KernelMemory


class Memory(unittest.TestCase):
    def setUp(self):
        x = torch.tensor(
            [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=torch.double
        )
        g = (x @ x.T).repeat(16, 4, 1, 1)
        g[:, 1] = 1.0
        self.m = KernelMemory(g, torch.tensor([1.0, 0.0]))
        self.r = torch.tensor([1, 1, -1, -1]).repeat(16)
        self.q = g[:2, :, 0]
        self.route = torch.tensor([[0, 0], [1, 1]])

    def test_repair(self):
        self.m.replace(self.r)
        clean, u = self.m.read(self.q, self.route)
        self.assertEqual(self.m.weight[0].tolist(), [4, 0, 4, 4])
        self.assertEqual(u.tolist(), [0.75, 0.75])
        flip = self.r.clone()
        flip[:4] *= -1
        self.m.replace(flip)
        self.assertEqual(self.m.read(self.q, self.route)[1].tolist(), [-0.75, 0.75])
        self.m.replace(self.r)
        torch.testing.assert_close(self.m.read(self.q, self.route)[0], clean)

    def test_insufficient_evidence(self):
        r = self.r.clone()
        r[::2] = 0
        self.m.replace(r)
        self.assertFalse(self.m.weight.any())
        r[3] = 0
        with self.assertRaises(ValueError):
            self.m.replace(r)

    def test_fallback(self):
        self.m.replace(self.r)
        self.q[:, 2] = self.q[:, 2].flip(-1)
        self.q[:, 3] = 0.5
        self.assertEqual(self.m.read(self.q, self.route)[1].tolist(), [0.0, 0.0])
        self.q[:, 2] *= 0.5
        self.assertEqual(self.m.read(self.q, self.route)[1].tolist(), [0.125, 0.125])
        self.assertEqual(self.m.read(self.q, self.route, True)[1].tolist(), [0.0, 0.0])

    def test_write(self):
        y, rel, dot = self.m(
            torch.tensor([[0.0, 2.0], [0.0, 3.0]]), torch.tensor([1.0, -0.5])
        )
        torch.testing.assert_close(y[:, 0], torch.tensor([0.04, -0.03]))
        torch.testing.assert_close(rel, dot.abs())

    def test_no_side(self):
        self.m.replace(self.r)
        with self.assertRaises(ValueError):
            self.m.read(self.q, torch.zeros((2, 3), dtype=torch.long))
