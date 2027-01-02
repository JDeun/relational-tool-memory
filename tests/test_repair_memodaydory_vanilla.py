import unittest

import rtm_repair_memodaydory_vanilla as v
import torch


class TestVanilla(unittest.TestCase):
    def test_linear(self):
        read = torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0]], dtype=v.DT)
        basis = v.directions(read, 2)
        x = torch.tensor([[1.0, 3.0, -1.0, 5.0], [4.0, 2.0, 0.0, 0.0]], dtype=v.DT)
        payload = torch.tensor([[2.0, 5.0], [0.0, -3.0]], dtype=v.DT)
        out = x + v.patch(x, basis, payload)
        torch.testing.assert_close(out @ basis, payload)
        torch.testing.assert_close(out @ read.T, x @ read.T)
        with self.assertRaises(ArithmeticError):
            v.directions(read, 3)

    def test_erasure(self):
        read = torch.eye(4, dtype=v.DT)[:2]
        z = v.directions(read, 2)
        base = torch.tensor([[1.0, 0.0, 1.0, 3.0], [1.0, 0.0, 2.0, 7.0]], dtype=v.DT)
        saved = base + v.patch(base, z, torch.zeros(2, 2, dtype=v.DT))
        torch.testing.assert_close(saved[0], saved[1])
        self.assertNotEqual(base.tolist()[0], base.tolist()[1])
