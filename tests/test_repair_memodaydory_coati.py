import unittest

import rtm_repair_memodaydory_coati as c
import torch


class Bound(unittest.TestCase):
    def test_rms(self):
        y = torch.tensor([[[3.0, 4.0, 0.0, 0.0]]], dtype=torch.double)
        s = torch.tensor([[1.0]], dtype=torch.double)
        self.assertAlmostEqual(float(c.rms_enclosure(y, s, 5)), 1 / 3)
        self.assertEqual(float(c.rms_enclosure(y, 6 * s, 1)), 6.0)

    def test_margin(self):
        coeff = torch.zeros(2, 8, dtype=torch.double)
        coeff[1, 0] = 1
        coeff[1, 7] = 2
        width = torch.ones(3, 2, dtype=torch.double)
        scores = torch.tensor([[0.0, 4.0], [3.0, 0.0], [1.0, 1.0]], dtype=torch.double)
        self.assertEqual(c.margins(scores, coeff, width).tolist(), [True, False, False])

    def test_branch(self):
        a = torch.tensor([True, True, False])
        x = c.stats(
            a, torch.tensor([True, False, True]), torch.tensor([False, True, True])
        )
        self.assertEqual(
            [x[k] for k in ("eligible", "unsafe", "changed", "certified")], [2, 0, 1, 1]
        )
