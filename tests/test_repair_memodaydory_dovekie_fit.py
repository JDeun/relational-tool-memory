import unittest

import rtm_repair_memodaydory_dovekie_fit as d
import torch


class Fit(unittest.TestCase):
    def test_exclusion(self):
        tools = torch.tensor([0, 0, 1, 1, 2, 2])
        x = torch.arange(48).reshape(6, 2, 2, 2).float()
        gram = d.kernel(x, x)
        y = torch.tensor([[1, 0], [1, 1], [0, 1], [0, 0], [0, 1], [0, 0]])

        def read(y):
            return d.cross(gram, y, tools, y[:, 0] != y[:, 1])[0]

        z = read(y)
        y[:2] = 0
        updated = read(y)
        self.assertTrue(d.same(updated[:4], z[:4]))
        self.assertFalse(d.same(updated[4:], z[4:]))
        with self.assertRaises(ValueError):
            d.cross(gram, y, tools, tools > 4)

    def test_no_peer(self):
        x = torch.arange(36).reshape(3, 2, 2, 3).double()
        x[1, 0, 0] = 0
        ref = x[:2].clone()
        z = d.kernel(x, ref)
        self.assertTrue(torch.allclose(z, d.kernel(x, ref, "fold"), atol=1e-14, rtol=0))
        x[-1, 1] *= -1
        moved = d.kernel(x, ref)
        self.assertTrue(d.same(z[:-1], moved[:-1]))
        self.assertFalse(d.same(z[-1], moved[-1]))

    def test_polarity(self):
        z = torch.tensor([[-1.0, 0.0], [1.0, 0.0]])
        sign = torch.tensor([[0, 1], [1, 0]])
        self.assertEqual(
            (d.polar(z, sign) > 0).tolist(), [[False, True], [False, False]]
        )
        scores = torch.tensor([[0.5, -1.0, 1.0], [0.0, -1.0, -1.0]])
        self.assertEqual(d.compose(scores, False).tolist(), [0.5, -1.0])
        self.assertEqual(d.compose(scores, True).tolist(), [1.0, -1.0])
