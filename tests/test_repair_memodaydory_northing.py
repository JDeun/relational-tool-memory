import unittest

import rtm_repair_memodaydory_northing as n
import torch


class NorthingTest(unittest.TestCase):
    def test_support(self):
        row = torch.tensor([[0, 0, 0, 0, 0, 8]], dtype=torch.double)
        self.assertEqual(n.b.reflect(row).tolist(), [[0, 0, 0, 8, 0, 0]])
        self.assertEqual(n.b.orient(row)[1].tolist(), [[-1, 1, -1, 1]])

    def test_no_read(self):
        x = torch.zeros(2, 4, dtype=torch.double)
        sign = torch.ones_like(x)
        use = torch.zeros(2, dtype=torch.bool)
        self.assertTrue(n.limited(None, None, x, sign, None, "matrix", 1, use).equal(x))

    def test_active(self):
        z = torch.tensor([[8, 0, 0, 0, 0, 0], [0, 0, 0, 8, 0, 0]], dtype=torch.double)
        ref = z.new_zeros(2, 4)
        theta = z.new_zeros(116)
        theta[-4:] = 4
        y = n.limited(
            None, z, ref, ref + 1, theta, "nonlinear", 0.25, torch.tensor([True, False])
        )
        self.assertEqual(y.tolist(), [[0.25] * 4, [0] * 4])

    def test_reflection(self):
        z = torch.tensor([[1, 3, 2, 2, 0, 0]], dtype=torch.double)
        grid = n.b.sources(4)
        x = n.y.posterior(z, grid)
        a = n.y.posterior(n.b.reflect(z), grid)
        torch.testing.assert_close(a, x * x.new_tensor([-1, 1, -1, 1]))
