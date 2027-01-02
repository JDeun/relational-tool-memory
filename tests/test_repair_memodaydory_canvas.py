import unittest

import rtm_repair_memodaydory_canvas as a
import torch


class CanvasTest(unittest.TestCase):
    def test_signs(self):
        x = torch.tensor([[0, 1, 2, 3, 2, 0]], dtype=torch.double)
        y = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        f, t, w = a.align(x, y, torch.tensor([0.5]))
        self.assertEqual(t[1].tolist(), [-1, 2, -3, 4])
        self.assertEqual(f[1].tolist(), [2, 1, 0, 0, 2, 3])
        self.assertEqual(w.tolist(), [0.75, 0.25])

    def test_zero_weight(self):
        x = torch.tensor([[1.0, 1.0], [2.0, 3.0], [3.0, 4.0]], dtype=torch.double)
        w = x.new_tensor([1, 1, 0])
        torch.testing.assert_close(a.ridge(x, x, w), a.y.ridge(x[:2], x[:2]))
