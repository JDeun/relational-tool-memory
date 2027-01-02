import unittest

import rtm_repair_memodaydory_manakin as t
import torch


class Contrast(unittest.TestCase):
    def test_equal(self):
        swap = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=t.D)
        eye = torch.eye(2, dtype=t.D)
        scores = t.matrices(
            torch.stack((swap, swap)),
            t.TIED,
            eye,
            torch.diag(torch.tensor([24 / 49, 0.0], dtype=t.D)),
        )
        before, after = scores["covariance"], scores["spectral"]
        self.assertEqual(before[0, 0].item(), before[1, 1].item())
        self.assertAlmostEqual((after[0, 0] - after[1, 1]).item(), 24 / 49)

    def test_independent_signs(self):
        x = torch.tensor([[[2.0, 0.0], [0.0, 2.0]]], dtype=t.D)
        a = torch.ones(1, dtype=t.D)
        base, erased = t.signals(x, (a, -a), 0.5)
        self.assertTrue(torch.allclose(erased, 5 * base))
