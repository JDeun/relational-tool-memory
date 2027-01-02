import unittest

import numpy as np
import rtm_repair_memodaydory_piedstarling as p
import torch


class Toy:
    def layer(self, x, j):
        return x + 0.15


class Reserved(unittest.TestCase):
    def test_uniform(self):
        np.testing.assert_allclose(p.mixture(np.ones(6) / 6), np.ones((3, 3)) / 3)

    def test_sign(self):
        x = torch.zeros((3, 9, 8), dtype=torch.float64)
        z = p.write(np.array([[0.1, 0.3, 0.6]]), np.eye(3))
        h, g = p.carry(Toy(), x, z)
        self.assertTrue(torch.all(g > 0))
        torch.testing.assert_close(h[:, -1, -3:] / g, z)
        self.assertEqual((h[:, -1, -3:].sum(1) > 0).tolist(), [False, False, True])
