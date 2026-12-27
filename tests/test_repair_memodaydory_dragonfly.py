import unittest

import rtm_repair_memodaydory_dragonfly as a
import torch


class Kernel(unittest.TestCase):
    def test_initial(self):
        empty = torch.zeros(3, 1, dtype=a.DT)
        rows = a.read(a.d.recurrent, a.parameters(empty))
        torch.testing.assert_close(
            rows[:, 0, :, 0], torch.full((3, 4), 0.25, dtype=a.DT)
        )
        self.assertEqual(int(rows[:, :, :, 1].count_nonzero()), 0)

    def test_axes(self):
        b = torch.tensor([[0.3, -0.4, 0.0, 0.7]], dtype=a.DT)
        for kernel in (a.d.recurrent, a.d.parallel):
            z = a.decode(a.read(kernel, a.parameters(b)))
            torch.testing.assert_close(a.reference(b), z, atol=1e-11, rtol=0)

    def test_dimension(self):
        with self.assertRaises(ValueError):
            a.parameters(torch.tensor([1.0]))

    def test_bad_gate(self):
        with self.assertRaises(ValueError):
            a.parameters(torch.zeros(1, 2), torch.ones(4) / 2)

    def test_neutral(self):
        b = torch.zeros((2, 4), dtype=a.DT)
        self.assertEqual(float(a.reference(b)[..., 1].abs().max()), 0.0)
